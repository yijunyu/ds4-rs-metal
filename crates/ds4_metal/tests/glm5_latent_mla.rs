//! Correctness gate for the DS4_MLA_LATENT absorb-into-QUERY rewrite (Step A1,
//! the design notes).
//!
//! The latent path replaces materializing per-head `k_abs`/`v_abs` (the ~11.3 GB
//! rings @ctx=3000) with: (1) `qk_low = qn·k_b` (fold W_UK into Q), (2) attend in
//! the head-shared latent space, (3) apply W_UV once. This is a pure reassociation
//! of the row-MLA path — `qn·k_abs ≡ qk_low·latent`, `Σp·v_abs ≡ lora·v_b` — so it
//! must match the trusted absorb + row-MLA output within f32 tolerance (NOT bit-
//! identical: the sum order differs and the softmax is online vs two-pass).
//!
//! No model: feeds the same random `latent` + Q8_0 `k_b`/`v_b` bytes to BOTH the
//! shipping absorb→row-MLA path and the new qk_lowrank→mla_attn_latent path, so the
//! quantization is identical and only the reassociation is exercised.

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

/// Pack `vals` (length multiple of 32) into Q8_0 blocks (34 B: f16 scale + 32 int8).
/// Uses a unit f16 scale (0x3C00) so dequant is the identity — both consumers read
/// the same bytes, which is all this equivalence test needs.
fn q8_bytes(vals: &[i8]) -> Vec<u8> {
    assert!(vals.len() % 32 == 0);
    let nblk = vals.len() / 32;
    let mut out = vec![0u8; nblk * 34];
    for b in 0..nblk {
        out[b * 34] = 0x00; // f16 1.0 = 0x3C00, little-endian
        out[b * 34 + 1] = 0x3C;
        for i in 0..32 {
            out[b * 34 + 2 + i] = vals[b * 32 + i] as u8;
        }
    }
    out
}

fn check(nh: usize, qk_nope: usize, qk_rope: usize, vhd: usize, kv_lora: usize, n_kv: usize) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut s = 0xA1B2_C3D4_1122_3344u64 ^ ((n_kv as u64) << 40) ^ ((kv_lora as u64) << 8);
    let scale = (qk_nope as f32 + qk_rope as f32).powf(-0.5);

    let latent: Vec<f32> = (0..n_kv * kv_lora).map(|_| rnd(&mut s)).collect();
    let q_nope: Vec<f32> = (0..nh * qk_nope).map(|_| rnd(&mut s)).collect();
    let q_pe: Vec<f32> = (0..nh * qk_rope).map(|_| rnd(&mut s)).collect();
    let k_pe: Vec<f32> = (0..n_kv * qk_rope).map(|_| rnd(&mut s)).collect();

    // k_b flat (h,l,d) d-contiguous, blocked on d: nh*kv_lora rows of qk_nope int8.
    let kb_i8: Vec<i8> = (0..nh * kv_lora * qk_nope)
        .map(|_| ((lcg(&mut s) % 17) as i8) - 8)
        .collect();
    // v_b flat (h,d,l) l-contiguous, blocked on l: nh*vhd rows of kv_lora int8.
    let vb_i8: Vec<i8> = (0..nh * vhd * kv_lora)
        .map(|_| ((lcg(&mut s) % 17) as i8) - 8)
        .collect();
    let kb = q8_bytes(&kb_i8);
    let vb = q8_bytes(&vb_i8);

    // ─── Reference: trusted absorb (derives k_abs/v_abs from latent·k_b) → row-MLA ─
    let out_ref = {
        let sc = d.batch_scope();
        let lat = sc.upload_f32(&latent);
        // k_abs[h,t,d] = Σ_l latent[t,l]·k_b[h,l,d]; strides match the [h,l,d] layout.
        let ka = sc
            .encode_glm_absorb_q8_0(
                &kb,
                &lat,
                kv_lora,
                qk_nope,
                n_kv,
                nh,
                1,
                qk_nope,
                kv_lora * qk_nope,
            )
            .expect("absorb k");
        // v_abs[h,t,d] = Σ_l latent[t,l]·v_b[h,d,l]; [h,d,l] layout (l fastest).
        let va = sc
            .encode_glm_absorb_q8_0(&vb, &lat, kv_lora, vhd, n_kv, nh, kv_lora, 1, vhd * kv_lora)
            .expect("absorb v");
        let qn = sc.upload_f32(&q_nope);
        let qp = sc.upload_f32(&q_pe);
        let kp = sc.upload_f32(&k_pe);
        let o = sc
            .encode_glm_mla_attn_row(
                &qn, &qp, &ka, &va, &kp, n_kv, nh, qk_nope, qk_rope, vhd, scale, n_kv,
            )
            .expect("row-mla");
        sc.flush_and_read(&o)
    };

    // ─── Latent: qk_lowrank (fold W_UK into Q) → mla_attn_latent (+ W_UV) ─────────
    let out_lat = {
        let sc = d.batch_scope();
        let lat = sc.upload_f32(&latent);
        let qn = sc.upload_f32(&q_nope);
        let qp = sc.upload_f32(&q_pe);
        let kp = sc.upload_f32(&k_pe);
        let qk_low = sc
            .encode_glm_qk_lowrank(&kb, &qn, nh, kv_lora, qk_nope)
            .expect("qk_lowrank");
        let o = sc
            .encode_glm_mla_attn_latent(
                &qk_low, &qp, &lat, &kp, &vb, n_kv, nh, kv_lora, qk_rope, vhd, scale,
            )
            .expect("mla-latent");
        sc.flush_and_read(&o)
    };

    assert_eq!(out_ref.len(), out_lat.len());
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (a, b) in out_ref.iter().zip(&out_lat) {
        max_abs = max_abs.max((a - b).abs());
        max_ref = max_ref.max(a.abs());
    }
    let rel = max_abs / (max_ref + 1e-6);
    eprintln!(
        "[latent-mla] nh={nh} n_kv={n_kv} kv_lora={kv_lora} qkn={qk_nope} qkr={qk_rope} vhd={vhd}: \
         max_abs_err={max_abs:.3e} max_ref={max_ref:.3e} rel={rel:.3e}"
    );
    // Reassociation + online-softmax vs two-pass over ~512-wide sums → f32 rounding
    // only. 1e-3 relative is comfortably above the observed noise, well below any
    // algorithmic-bug signal.
    assert!(
        rel < 1e-3,
        "latent MLA diverges from absorb+row-MLA: rel={rel:.3e}"
    );
}

/// Small shapes — fast, exercises every index path.
#[test]
fn latent_mla_small_matches_rowmla() {
    check(2, 32, 16, 32, 64, 40);
    check(4, 64, 32, 48, 128, 70);
}

/// GLM-5.2 real shapes: nh=64, qk_nope=192, qk_rope=64, vhd=128, kv_lora=512.
#[test]
fn latent_mla_glm_shapes_matches_rowmla() {
    check(64, 192, 64, 128, 512, 96);
}
