//! Gate for the batched-prefill matmul primitives: each `glm_matmul_*`
//! (`[rows×d_in]` @ Wᵀ in one dispatch) must be BIT-IDENTICAL to calling the
//! single-row `glm_matvec_*` once per row — the 2D-grid kernels replicate the
//! matvec's block→subblock→k reduction exactly, so batching is a pure
//! dispatch/occupancy/bandwidth change, not a numeric one.
//!
//! Also reports a wall-clock ratio (batched vs row-loop) so the prefill bandwidth
//! win is visible — but the CORRECTNESS assertion is bit-identity, not timing.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

/// Valid random blocks per type (sane f16 super-scale, rest random) — same scheme
/// as glm5_qk_matvec's `synth`.
fn synth(d_out: usize, n_blk: usize, blk_bytes: usize, tt: GgmlType, s: &mut u64) -> Vec<u8> {
    let mut bytes = vec![0u8; d_out * n_blk * blk_bytes];
    for blk in bytes.chunks_mut(blk_bytes) {
        for b in blk.iter_mut() {
            *b = (lcg(s) & 0xff) as u8;
        }
        match tt {
            GgmlType::Q6_K => {
                blk[blk_bytes - 2] = 0x00;
                blk[blk_bytes - 1] = 0x3C;
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                blk[0] = 0x00;
                blk[1] = 0x3C;
                blk[2] = 0x00;
                blk[3] = 0x3C;
            }
            _ => {
                blk[0] = 0x00;
                blk[1] = 0x3C;
            }
        }
    }
    bytes
}

fn matvec(d: &MetalDispatcher, tt: GgmlType, w: &[u8], x: &[f32], d_out: usize) -> Vec<f32> {
    match tt {
        GgmlType::Q8_0 => d.glm_matvec_q8_0(w, x, d_out),
        GgmlType::Q5_K => d.glm_matvec_q5_k(w, x, d_out),
        GgmlType::Q4_K => d.glm_matvec_q4_k(w, x, d_out),
        GgmlType::Q6_K => d.glm_matvec_q6_k(w, x, d_out),
        _ => unreachable!(),
    }
    .expect("matvec")
}

fn matmul(
    d: &MetalDispatcher,
    tt: GgmlType,
    w: &[u8],
    x: &[f32],
    rows: usize,
    d_in: usize,
    d_out: usize,
) -> Vec<f32> {
    match tt {
        GgmlType::Q8_0 => d.glm_matmul_q8_0(w, x, rows, d_in, d_out),
        GgmlType::Q5_K => d.glm_matmul_q5_k(w, x, rows, d_in, d_out),
        GgmlType::Q4_K => d.glm_matmul_q4_k(w, x, rows, d_in, d_out),
        GgmlType::Q6_K => d.glm_matmul_q6_k(w, x, rows, d_in, d_out),
        _ => unreachable!(),
    }
    .expect("matmul")
}

fn check(
    tt: GgmlType,
    wpb: usize,
    bpb: usize,
    kind: &str,
    rows: usize,
    n_blk: usize,
    d_out: usize,
) {
    let d = MetalDispatcher::new().expect("metal init");
    let d_in = n_blk * wpb;
    let mut s =
        0xBA7C_4ED0_C0FF_EE11u64 ^ ((rows as u64) << 40) ^ ((d_in as u64) << 12) ^ d_out as u64;
    let w = synth(d_out, n_blk, bpb, tt, &mut s);
    let x: Vec<f32> = (0..rows * d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();

    let t_ref = std::time::Instant::now();
    let mut refv = vec![0.0f32; rows * d_out];
    for r in 0..rows {
        let o = matvec(&d, tt, &w, &x[r * d_in..r * d_in + d_in], d_out);
        refv[r * d_out..(r + 1) * d_out].copy_from_slice(&o);
    }
    let ref_s = t_ref.elapsed().as_secs_f64();

    let t_bat = std::time::Instant::now();
    let got = matmul(&d, tt, &w, &x, rows, d_in, d_out);
    let bat_s = t_bat.elapsed().as_secs_f64();

    assert_eq!(got.len(), rows * d_out);
    let mismatch = refv
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[matmul {kind}] rows={rows} d_in={d_in} d_out={d_out}: {mismatch}/{} bit-mismatches \
         | row-loop {ref_s:.4}s vs batched {bat_s:.4}s ({:.2}x)",
        refv.len(),
        ref_s / bat_s.max(1e-9)
    );
    assert_eq!(
        mismatch, 0,
        "{kind} batched matmul != per-row matvec (bit-identical required)"
    );
}

#[test]
fn matmul_q8_0_bit_identical() {
    check(GgmlType::Q8_0, 32, 34, "Q8_0", 8, 8, 64);
    check(GgmlType::Q8_0, 32, 34, "Q8_0", 64, 192, 512); // GLM-ish projection
}
#[test]
fn matmul_q5_k_bit_identical() {
    check(GgmlType::Q5_K, 256, 176, "Q5_K", 8, 2, 64);
    check(GgmlType::Q5_K, 256, 176, "Q5_K", 64, 24, 512);
}
#[test]
fn matmul_q4_k_bit_identical() {
    check(GgmlType::Q4_K, 256, 144, "Q4_K", 8, 2, 64);
    check(GgmlType::Q4_K, 256, 144, "Q4_K", 64, 24, 512);
}
#[test]
fn matmul_q6_k_bit_identical() {
    check(GgmlType::Q6_K, 256, 210, "Q6_K", 8, 2, 64);
    check(GgmlType::Q6_K, 256, 210, "Q6_K", 64, 24, 512);
}
