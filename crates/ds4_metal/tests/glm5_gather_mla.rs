//! Gate for the long-context gather lever (the design notes).
//!
//! The byte-identity invariant the gather rewrite rests on: running the MLA over
//! the top-k positions *masked in the full n_kv sequence* must be BIT-IDENTICAL
//! to running it over those same positions *gathered compactly in ascending
//! position order*. fp32 sums are non-associative, so this only holds if the
//! gather preserves ascending position order — which is exactly what G1 mandates.
//!
//! This is a no-model test (a >2048-ctx real prefill is ~21 h): it feeds the
//! existing `encode_glm_mla_attn` kernel directly-built random k_abs/v_abs/k_pe,
//! so it isolates the gather reformulation from the absorb (which is per-position
//! independent → trivially commutes with the gather).

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn rnd(s: &mut u64) -> f32 {
    ((lcg(s) % 4000) as f32 / 1000.0) - 2.0
}

/// Masked full-seq MLA over `selected` (ascending) ≡ compacted-seq MLA over the
/// gathered selected rows. Asserts the last query row matches bit-for-bit.
fn check(nh: usize, qk_nope: usize, qk_rope: usize, vhd: usize, n_kv: usize, k_sel: usize) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut s = 0x5EED_1234_ABCD_9999u64 ^ ((n_kv as u64) << 32) ^ (k_sel as u64);
    let scale = (qk_nope as f32 + qk_rope as f32).powf(-0.5);

    // Per-(head,position) absorbed K/V and per-position k_pe — random f32, exactly
    // the layout encode_glm_mla_attn reads (k_abs/v_abs head-major, k_pe pos-major).
    let k_abs: Vec<f32> = (0..nh * n_kv * qk_nope).map(|_| rnd(&mut s)).collect();
    let v_abs: Vec<f32> = (0..nh * n_kv * vhd).map(|_| rnd(&mut s)).collect();
    let k_pe: Vec<f32> = (0..n_kv * qk_rope).map(|_| rnd(&mut s)).collect();
    // The new query (per head): nope + pe parts.
    let q_nope_new: Vec<f32> = (0..nh * qk_nope).map(|_| rnd(&mut s)).collect();
    let q_pe_new: Vec<f32> = (0..nh * qk_rope).map(|_| rnd(&mut s)).collect();

    // An ascending selected subset of size k_sel out of n_kv (the sorted top-k).
    let mut selected: Vec<usize> = Vec::with_capacity(k_sel);
    {
        let mut pool: Vec<usize> = (0..n_kv).collect();
        // Fisher–Yates pick k_sel, then sort ascending (G1's ordering).
        for i in 0..k_sel {
            let j = i + (lcg(&mut s) as usize) % (n_kv - i);
            pool.swap(i, j);
            selected.push(pool[i]);
        }
        selected.sort_unstable();
    }

    // ─── Path A: full square, mask = top-k on the last row ───────────────────
    let last_a = n_kv - 1;
    let mut q_nope_a = vec![0.0f32; n_kv * nh * qk_nope];
    let mut q_pe_a = vec![0.0f32; n_kv * nh * qk_rope];
    for h in 0..nh {
        q_nope_a[(last_a * nh + h) * qk_nope..(last_a * nh + h) * qk_nope + qk_nope]
            .copy_from_slice(&q_nope_new[h * qk_nope..h * qk_nope + qk_nope]);
        q_pe_a[(last_a * nh + h) * qk_rope..(last_a * nh + h) * qk_rope + qk_rope]
            .copy_from_slice(&q_pe_new[h * qk_rope..h * qk_rope + qk_rope]);
    }
    let mut mask_a = vec![0u8; n_kv * n_kv];
    for &t in &selected {
        mask_a[last_a * n_kv + t] = 1;
    }
    let out_a = {
        let sc = d.batch_scope();
        let qn = sc.upload_f32(&q_nope_a);
        let qp = sc.upload_f32(&q_pe_a);
        let ka = sc.upload_f32(&k_abs);
        let va = sc.upload_f32(&v_abs);
        let kp = sc.upload_f32(&k_pe);
        let mk = sc.upload_u8(&mask_a);
        let o = sc
            .encode_glm_mla_attn(
                &qn, &qp, &ka, &va, &kp, &mk, n_kv, nh, qk_nope, qk_rope, vhd, scale, n_kv,
            )
            .expect("mla A");
        let full = sc.flush_and_read(&o);
        full[last_a * nh * vhd..(last_a + 1) * nh * vhd].to_vec()
    };

    // ─── Path B: gather the selected rows compactly (ascending), all-allowed ──
    let last_b = k_sel - 1;
    let mut k_abs_b = vec![0.0f32; nh * k_sel * qk_nope];
    let mut v_abs_b = vec![0.0f32; nh * k_sel * vhd];
    let mut k_pe_b = vec![0.0f32; k_sel * qk_rope];
    for (kk, &t) in selected.iter().enumerate() {
        for h in 0..nh {
            k_abs_b[(h * k_sel + kk) * qk_nope..(h * k_sel + kk) * qk_nope + qk_nope]
                .copy_from_slice(
                    &k_abs[(h * n_kv + t) * qk_nope..(h * n_kv + t) * qk_nope + qk_nope],
                );
            v_abs_b[(h * k_sel + kk) * vhd..(h * k_sel + kk) * vhd + vhd]
                .copy_from_slice(&v_abs[(h * n_kv + t) * vhd..(h * n_kv + t) * vhd + vhd]);
        }
        k_pe_b[kk * qk_rope..kk * qk_rope + qk_rope]
            .copy_from_slice(&k_pe[t * qk_rope..t * qk_rope + qk_rope]);
    }
    let mut q_nope_b = vec![0.0f32; k_sel * nh * qk_nope];
    let mut q_pe_b = vec![0.0f32; k_sel * nh * qk_rope];
    for h in 0..nh {
        q_nope_b[(last_b * nh + h) * qk_nope..(last_b * nh + h) * qk_nope + qk_nope]
            .copy_from_slice(&q_nope_new[h * qk_nope..h * qk_nope + qk_nope]);
        q_pe_b[(last_b * nh + h) * qk_rope..(last_b * nh + h) * qk_rope + qk_rope]
            .copy_from_slice(&q_pe_new[h * qk_rope..h * qk_rope + qk_rope]);
    }
    let mut mask_b = vec![0u8; k_sel * k_sel];
    for kk in 0..k_sel {
        mask_b[last_b * k_sel + kk] = 1; // all gathered cols allowed
    }
    let out_b = {
        let sc = d.batch_scope();
        let qn = sc.upload_f32(&q_nope_b);
        let qp = sc.upload_f32(&q_pe_b);
        let ka = sc.upload_f32(&k_abs_b);
        let va = sc.upload_f32(&v_abs_b);
        let kp = sc.upload_f32(&k_pe_b);
        let mk = sc.upload_u8(&mask_b);
        let o = sc
            .encode_glm_mla_attn(
                &qn, &qp, &ka, &va, &kp, &mk, k_sel, nh, qk_nope, qk_rope, vhd, scale, k_sel,
            )
            .expect("mla B");
        let full = sc.flush_and_read(&o);
        full[last_b * nh * vhd..(last_b + 1) * nh * vhd].to_vec()
    };

    // ─── Path C: single-row MLA (no mask) over the gathered compact buffers ──
    // q holds ONLY the new query ([nh·*]); reuses k_abs_b/v_abs_b/k_pe_b from B.
    let out_c = {
        let sc = d.batch_scope();
        let qn = sc.upload_f32(&q_nope_new);
        let qp = sc.upload_f32(&q_pe_new);
        let ka = sc.upload_f32(&k_abs_b);
        let va = sc.upload_f32(&v_abs_b);
        let kp = sc.upload_f32(&k_pe_b);
        let o = sc
            .encode_glm_mla_attn_row(
                &qn, &qp, &ka, &va, &kp, k_sel, nh, qk_nope, qk_rope, vhd, scale, k_sel,
            )
            .expect("mla C");
        sc.flush_and_read(&o)
    };

    assert_eq!(out_a.len(), out_b.len());
    assert_eq!(out_a.len(), out_c.len());
    let mm_b = out_a
        .iter()
        .zip(&out_b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let mm_c = out_a
        .iter()
        .zip(&out_c)
        .filter(|(a, c)| a.to_bits() != c.to_bits())
        .count();
    eprintln!(
        "[gather-mla] nh={nh} n_kv={n_kv} k_sel={k_sel} qkn={qk_nope} qkr={qk_rope} vhd={vhd}: \
         square-gather {mm_b}/{n} row-gather {mm_c}/{n} bit-mismatches",
        n = out_a.len()
    );
    assert_eq!(
        mm_b, 0,
        "square gather MLA not bit-identical to masked full-seq MLA"
    );
    assert_eq!(
        mm_c, 0,
        "row gather MLA not bit-identical to masked full-seq MLA"
    );
}

/// Active top-k: a strict subset is gathered. This is the >2048 production path.
#[test]
fn gather_mla_subset_bit_identical() {
    check(4, 8, 4, 6, 64, 20);
    check(8, 16, 8, 10, 100, 37);
    check(2, 32, 16, 24, 200, 128);
}

/// GLM-shaped heads/dims (nh=64, qk_nope=128, qk_rope=64, vhd=128) at a modest
/// n_kv, strict subset — same shapes the real kernel runs.
#[test]
fn gather_mla_glm_shapes_bit_identical() {
    check(64, 128, 64, 128, 96, 40);
}

/// Degenerate: k_sel == n_kv (the <2048 identity-gather path). Must be exact —
/// here the gather is the identity permutation, so it is the strongest check that
/// the reformulation introduces no reordering of its own.
#[test]
fn gather_mla_full_select_identity() {
    check(4, 8, 4, 6, 48, 48);
    check(8, 16, 8, 10, 70, 70);
}
