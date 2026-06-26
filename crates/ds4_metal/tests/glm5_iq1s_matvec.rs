//! Correctness gate for the GLM weight-prep lever: the GPU IQ1_S inline-dequant
//! matvec (`glm_matvec_iq1_s`) must equal the proven CPU path (dequant the same
//! IQ1_S bytes to f32, then matvec). Same bytes both sides → isolates the kernel's
//! inline dequant + reduction. Synthetic IQ1_S (no 202 GB model needed).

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

#[test]
fn glm_iq1s_matvec_matches_cpu_dequant() {
    let d = MetalDispatcher::new().expect("metal init");
    let mut seed = 0x1234_5678_9abc_def0u64;

    // The GPU weight buffer is cached by (ptr, len) (no-copy of the model mmap,
    // whose tensor addresses are stable for a whole run). This synthetic test
    // allocates a fresh same-length `bytes` Vec per shape; if the allocator
    // recycles a freed address the cache would ABA to a stale buffer. Keep every
    // shape's bytes alive so addresses can't recycle — mirrors the real run.
    let mut keepalive: Vec<Vec<u8>> = Vec::new();

    for &(d_out, n_blk) in &[(8usize, 2usize), (16, 1), (5, 3), (32, 4)] {
        let d_in = n_blk * 256;
        // Synthetic IQ1_S weight: per 50 B block set d = f16 1.0 (0x3C00) so the
        // super-scale stays sane (random f16 could be NaN/Inf); randomize the
        // qs/qh (sub-scale, sign, 11-bit grid indices) — the bits the kernel must
        // decode. Any byte values form a valid IQ1_S block (indices are masked).
        let mut bytes = vec![0u8; d_out * n_blk * 50];
        for blk in bytes.chunks_mut(50) {
            blk[0] = 0x00;
            blk[1] = 0x3C; // f16 1.0
            for b in &mut blk[2..50] {
                *b = (lcg(&mut seed) & 0xff) as u8;
            }
        }
        let x: Vec<f32> = (0..d_in)
            .map(|_| ((lcg(&mut seed) % 2000) as f32 / 1000.0) - 1.0)
            .collect();

        // CPU reference: dequant the SAME bytes to f32, then plain matvec.
        let w = dequant_blocks(GgmlType::IQ1_S, &bytes, d_out * d_in).expect("cpu dequant");
        let mut refv = vec![0.0f32; d_out];
        for r in 0..d_out {
            let mut a = 0.0f32;
            for k in 0..d_in {
                a += w[r * d_in + k] * x[k];
            }
            refv[r] = a;
        }

        // GPU inline-dequant matvec.
        let got = d
            .glm_matvec_iq1_s(&bytes, &x, d_out)
            .expect("gpu iq1s matvec");
        assert_eq!(got.len(), d_out);

        let maxd = refv
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mag = refv.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        eprintln!("d_out={d_out} n_blk={n_blk} (d_in={d_in}): max|Δ|={maxd:.3e} (mag {mag:.3e})");
        // f32 reduction-order differs (GPU threadgroup vs CPU sequential) → tiny rel tol.
        assert!(
            maxd <= 1e-3 * mag.max(1.0),
            "IQ1_S GPU matvec mismatch: max|Δ|={maxd:.3e} (mag {mag:.3e})"
        );
        keepalive.push(bytes);
    }
    drop(keepalive);
    eprintln!("GPU IQ1_S inline-dequant matvec == CPU dequant+matvec ✓");
}
