//! Correctness gate for the P1 dense lever: the GPU Q8_0 / Q5_K inline-dequant
//! matvecs (`glm_matvec_q8_0` / `glm_matvec_q5_k`) must equal the proven CPU path
//! (dequant the same bytes to f32, then matvec). Same bytes both sides → isolates
//! the kernel's inline dequant + reduction. These two types are the bulk of the
//! dense f32 weight cache (o_proj/q_a/q_b/kv_a/indexer/shared).

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::dequant_blocks;
use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

/// `blk_bytes`-long blocks of `wpb` weights each, with a sane f16 super-scale
/// (random scales would give NaN/Inf), the rest random — every byte pattern is a
/// valid block (k-quant scales/nibbles are masked in the kernel). d placement by
/// type: Q8_0 d@0; Q4_K/Q5_K d@0,dmin@2; Q6_K d@end (blk[bpb-2..]).
fn synth(d_out: usize, n_blk: usize, blk_bytes: usize, tt: GgmlType, seed: &mut u64) -> Vec<u8> {
    let mut bytes = vec![0u8; d_out * n_blk * blk_bytes];
    for blk in bytes.chunks_mut(blk_bytes) {
        for b in blk.iter_mut() {
            *b = (lcg(seed) & 0xff) as u8;
        }
        match tt {
            GgmlType::Q6_K => {
                // d (f16 1.0) at the last 2 bytes; scales[16] are i8 (any value ok).
                blk[blk_bytes - 2] = 0x00;
                blk[blk_bytes - 1] = 0x3C;
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                blk[0] = 0x00;
                blk[1] = 0x3C; // d = f16 1.0
                blk[2] = 0x00;
                blk[3] = 0x3C; // dmin = f16 1.0
            }
            _ => {
                blk[0] = 0x00;
                blk[1] = 0x3C; // d = f16 1.0
            }
        }
    }
    bytes
}

fn check(tt: GgmlType, wpb: usize, blk_bytes: usize, kind: &str) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut seed = 0xDEADBEEF_0BADF00Du64;
    let mut keepalive: Vec<Vec<u8>> = Vec::new();

    for &(d_out, n_blk) in &[(8usize, 2usize), (16, 1), (5, 3), (32, 4)] {
        let d_in = n_blk * wpb;
        let bytes = synth(d_out, n_blk, blk_bytes, tt, &mut seed);
        let x: Vec<f32> = (0..d_in)
            .map(|_| ((lcg(&mut seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect();

        let w = dequant_blocks(tt, &bytes, d_out * d_in).expect("cpu dequant");
        let mut refv = vec![0.0f32; d_out];
        for r in 0..d_out {
            let mut a = 0.0f32;
            for k in 0..d_in {
                a += w[r * d_in + k] * x[k];
            }
            refv[r] = a;
        }

        let got = match tt {
            GgmlType::Q8_0 => d.glm_matvec_q8_0(&bytes, &x, d_out),
            GgmlType::Q5_K => d.glm_matvec_q5_k(&bytes, &x, d_out),
            GgmlType::Q4_K => d.glm_matvec_q4_k(&bytes, &x, d_out),
            GgmlType::Q6_K => d.glm_matvec_q6_k(&bytes, &x, d_out),
            _ => unreachable!(),
        }
        .expect("gpu qk matvec");
        assert_eq!(got.len(), d_out);

        let maxd = refv
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mag = refv.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        eprintln!(
            "[{kind}] d_out={d_out} n_blk={n_blk} (d_in={d_in}): max|Δ|={maxd:.3e} (mag {mag:.3e})"
        );
        assert!(
            maxd <= 1e-3 * mag.max(1.0),
            "{kind} GPU matvec mismatch: max|Δ|={maxd:.3e} (mag {mag:.3e})"
        );
        keepalive.push(bytes);
    }
    drop(keepalive);
    eprintln!("GPU {kind} inline-dequant matvec == CPU dequant+matvec ✓");
}

#[test]
fn glm_q8_0_matvec_matches_cpu_dequant() {
    check(GgmlType::Q8_0, 32, 34, "Q8_0");
}

#[test]
fn glm_q5_k_matvec_matches_cpu_dequant() {
    check(GgmlType::Q5_K, 256, 176, "Q5_K");
}

#[test]
fn glm_q4_k_matvec_matches_cpu_dequant() {
    check(GgmlType::Q4_K, 256, 144, "Q4_K");
}

#[test]
fn glm_q6_k_matvec_matches_cpu_dequant() {
    check(GgmlType::Q6_K, 256, 210, "Q6_K");
}
