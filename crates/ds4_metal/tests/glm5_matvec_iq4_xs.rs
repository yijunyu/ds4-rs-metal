//! Bit-identity gate for the inline IQ4_XS matvec (the UD-dynamic-quant ffn_down
//! lever). The kernel must be BYTE-IDENTICAL to the path it replaces —
//! `dequant_iq4_xs` on CPU then `glm_matvec_f32` on GPU — so switching the ~4
//! IQ4_XS-down MoE layers off the f32 fallback keeps decode GEN_IDS unchanged.
//!
//! It is element-strided with the same threadgroup tree reduction as
//! `glm_matvec_f32`, and dequants each element with the same arithmetic as
//! `dequant_iq4_xs`, so the accumulation order AND the per-element values match.
//! Random (but valid) IQ4_XS blocks isolate the kernel from the real model.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn check(d_out: usize, n_blk: usize) {
    let d = MetalDispatcher::new().expect("metal init");
    let d_in = n_blk * 256;
    let mut s = 0xABCD_1234_0000_9999u64 ^ ((d_out as u64) << 20) ^ (n_blk as u64);

    // Random but VALID block_iq4_xs (136 B): the f16 super-scale is forced to a
    // small positive normal (exp≈2^-3..2^0) so no NaN/Inf; scales + qs are random.
    let mut w = vec![0u8; d_out * n_blk * 136];
    for blk in w.chunks_mut(136) {
        let exp = 0x0Cu16 + (lcg(&mut s) as u16 & 3);
        let man = lcg(&mut s) as u16 & 0x3ff;
        let hv = (exp << 10) | man; // sign bit 0
        blk[0] = hv as u8;
        blk[1] = (hv >> 8) as u8;
        for b in &mut blk[2..] {
            *b = lcg(&mut s) as u8;
        }
    }
    let x: Vec<f32> = (0..d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();

    let inline = d.glm_matvec_iq4_xs(&w, &x, d_out).expect("iq4_xs inline");
    let deq = ds4_engine::glm5_stream::dequant_blocks(GgmlType::IQ4_XS, &w, d_out * d_in)
        .expect("dequant");
    let key = format!("iq4xs_ref_{d_out}_{n_blk}");
    let refr = d
        .glm_matvec_f32_expert_cached(&key, || Ok(deq), &x, d_out)
        .expect("f32 ref");

    assert_eq!(inline.len(), refr.len());
    let mm = inline
        .iter()
        .zip(&refr)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let (mut maxabs, mut maxulp, mut sample) = (0.0f32, 0i64, String::new());
    for (i, (a, b)) in inline.iter().zip(&refr).enumerate() {
        let da = (a - b).abs();
        if da > maxabs {
            maxabs = da;
        }
        let ulp = (a.to_bits() as i64 - b.to_bits() as i64).abs();
        if ulp > maxulp {
            maxulp = ulp;
            sample = format!("row{i}: inline={a:.9} ref={b:.9}");
        }
    }
    eprintln!(
        "[iq4xs] d_out={d_out} n_blk={n_blk} (d_in={d_in}): {mm}/{d_out} bit-mismatches, max|Δ|={maxabs:.2e} maxULP={maxulp} [{sample}]"
    );
    assert_eq!(
        mm, 0,
        "IQ4_XS inline matvec not bit-identical to f32-dequant path"
    );
}

#[test]
fn iq4_xs_matvec_bit_identical() {
    check(64, 6); // d_in=1536 (moe_intermediate-ish), tcnt=256
    check(128, 24); // d_in=6144 (hidden), tcnt=256
    check(7, 1); // d_in=256, tcnt<256 (small-block reduction path)
    check(33, 2); // d_in=512, odd d_out
}
