//! Correctness gate for the MoE-expert weight-prep lever: the GPU IQ3_XXS / IQ2_XXS
//! inline-dequant matvecs (`glm_matvec_iq3_xxs` / `glm_matvec_iq2_xxs`) must equal
//! the proven CPU path (dequant the same i-quant bytes to f32, then matvec). Same
//! bytes both sides → isolates the kernel's inline dequant + reduction. Synthetic
//! blocks (no 202 GB model needed). These two types are ~98% of the routed experts
//! (ffn_down=IQ3_XXS, ffn_gate/up=IQ2_XXS).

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

/// Build a synthetic super-block tensor of `d_out` rows × `n_blk` blocks, each
/// `blk_bytes` long: f16 super-scale d = 1.0 (bytes 0..2), the rest random (every
/// byte pattern forms a valid i-quant block — grid indices are u8 → in-range, sign
/// nibbles masked). `randomize` covers bytes 2..blk_bytes.
fn synth(d_out: usize, n_blk: usize, blk_bytes: usize, seed: &mut u64) -> Vec<u8> {
    let mut bytes = vec![0u8; d_out * n_blk * blk_bytes];
    for blk in bytes.chunks_mut(blk_bytes) {
        blk[0] = 0x00;
        blk[1] = 0x3C; // f16 1.0
        for b in &mut blk[2..blk_bytes] {
            *b = (lcg(seed) & 0xff) as u8;
        }
    }
    bytes
}

fn check(tt: GgmlType, blk_bytes: usize, kind: &str) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut seed = 0xC0FFEE_1234_5678u64;
    // Keep every shape's bytes alive so the (ptr,len) weight cache can't ABA to a
    // recycled address (the real run's mmap addresses are stable; see iq1s gate).
    let mut keepalive: Vec<Vec<u8>> = Vec::new();

    for &(d_out, n_blk) in &[(8usize, 2usize), (16, 1), (5, 3), (32, 4)] {
        let d_in = n_blk * 256;
        let bytes = synth(d_out, n_blk, blk_bytes, &mut seed);
        let x: Vec<f32> = (0..d_in)
            .map(|_| ((lcg(&mut seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect();

        // CPU reference: dequant the SAME bytes to f32, then plain matvec.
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
            GgmlType::IQ3_XXS => d.glm_matvec_iq3_xxs(&bytes, &x, d_out),
            GgmlType::IQ2_XXS => d.glm_matvec_iq2_xxs(&bytes, &x, d_out),
            _ => unreachable!(),
        }
        .expect("gpu xxs matvec");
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
        // f32 reduction-order differs (GPU threadgroup vs CPU sequential) → tiny rel tol.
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
fn glm_iq3_xxs_matvec_matches_cpu_dequant() {
    check(GgmlType::IQ3_XXS, 98, "IQ3_XXS");
}

#[test]
fn glm_iq2_xxs_matvec_matches_cpu_dequant() {
    check(GgmlType::IQ2_XXS, 66, "IQ2_XXS");
}
