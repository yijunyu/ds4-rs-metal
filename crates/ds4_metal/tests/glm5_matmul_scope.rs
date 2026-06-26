//! Gate for the scope-level batched matmul (the batched-prefill front's bridge
//! primitive): `BatchScope::encode_glm_matmul_qk` ([rows×d_in] @ Wᵀ in one
//! dispatch, folded into a scope) must be BIT-IDENTICAL to looping
//! `encode_glm_matvec_qk` per row in a scope — same kernels, same reduction.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn synth(d_out: usize, n_blk: usize, bpb: usize, tt: GgmlType, s: &mut u64) -> Vec<u8> {
    let mut bytes = vec![0u8; d_out * n_blk * bpb];
    for blk in bytes.chunks_mut(bpb) {
        for b in blk.iter_mut() {
            *b = (lcg(s) & 0xff) as u8;
        }
        match tt {
            GgmlType::Q6_K => {
                blk[bpb - 2] = 0x00;
                blk[bpb - 1] = 0x3C;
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
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ ((rows as u64) << 32) ^ (d_in as u64);
    let w = synth(d_out, n_blk, bpb, tt, &mut s);
    let x: Vec<f32> = (0..rows * d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();

    // Reference: per-row encode_glm_matvec_qk in a scope, stacked.
    let mut refv = vec![0.0f32; rows * d_out];
    for r in 0..rows {
        let sc = d.batch_scope();
        let xr = sc.upload_f32(&x[r * d_in..r * d_in + d_in]);
        let o = sc
            .encode_glm_matvec_qk(&w, &xr, d_out, tt)
            .expect("matvec_qk");
        let v = sc.flush_and_read(&o);
        refv[r * d_out..(r + 1) * d_out].copy_from_slice(&v);
    }

    // Batched: one encode_glm_matmul_qk.
    let got = {
        let sc = d.batch_scope();
        let xd = sc.upload_f32(&x);
        let o = sc
            .encode_glm_matmul_qk(&w, &xd, rows, d_in, d_out, tt)
            .expect("matmul_qk");
        sc.flush_and_read(&o)
    };

    assert_eq!(got.len(), rows * d_out);
    let mismatch = refv
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[matmul-scope {kind}] rows={rows} d_in={d_in} d_out={d_out}: {mismatch}/{} bit-mismatches",
        refv.len()
    );
    assert_eq!(mismatch, 0, "{kind} scope matmul != per-row scope matvec");
}

#[test]
fn matmul_scope_bit_identical() {
    check(GgmlType::Q8_0, 32, 34, "Q8_0", 16, 16, 128);
    check(GgmlType::Q5_K, 256, 176, "Q5_K", 16, 4, 128);
    check(GgmlType::Q6_K, 256, 210, "Q6_K", 16, 4, 128);
    check(GgmlType::Q4_K, 256, 144, "Q4_K", 16, 4, 128);
}
