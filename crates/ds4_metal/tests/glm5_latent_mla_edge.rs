//! EDGE-CASE gate for the DS4_MLA_LATENT absorb-into-QUERY path (Step A1,
//! the design notes). Companion to `glm5_latent_mla.rs`, which proves
//! the latent path agrees with the trusted absorb→row-MLA path at typical shapes.
//!
//! This file attacks the boundaries that the happy-path gate cannot see:
//!
//!   1. `seq == 1` — the online softmax's FIRST iteration runs with `M = -INFINITY`,
//!      so `corr = exp(-INF - sc)`. Correct only because `lora[]` is pre-zeroed
//!      (`0 * 0 == 0`, not NaN). One column also means `S == p == 1` exactly.
//!   2. ALL-EQUAL scores (q_nope = q_pe = 0 → every `sc == 0`) — every `corr` is
//!      `exp(0) == 1`, so the rescale must be an exact no-op and the result must be
//!      the plain mean of the latent pushed through W_UV. Checked against a CLOSED
//!      FORM, not against the other GPU path.
//!   3. A -INFINITY score in COLUMN 0 — the two-pass row-MLA masks it out correctly
//!      (`exp(-INF - finite) == 0`), but the online softmax hits
//!      `exp(-INF - -INF) == NaN` on its first iteration and poisons the head. See
//!      `latent_mla_neg_inf_first_column_must_not_nan` (currently #[ignore]d: it
//!      documents a KNOWN divergence and must be un-ignored with the guard fix).
//!   4. Encoder guard REJECTIONS — `threadgroup float lora[512]` is hard-coded while
//!      `kv_lora` is a runtime arg, and both kernels assume `dim % 32 == 0` to keep
//!      each Q8_0 row block-aligned. Those guards are the only thing standing between
//!      a differently-shaped model and a silent threadgroup overflow / misread, so
//!      they get their own tests.
//!   5. An INDEPENDENT CPU oracle at fully asymmetric dims (every dim distinct). The
//!      happy-path gate only proves the two GPU paths agree with EACH OTHER — a shared
//!      wrong assumption about the Q8_0 k_b/v_b layout would pass it. This recomputes
//!      the reassociation from the flat layout definition in plain Rust.
//!
//! No model, no weights: synthetic latent + Q8_0 k_b/v_b bytes only.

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
/// Small-magnitude variant. The oracle test needs a NON-degenerate softmax: with
/// full-range values the 512-long latent dot drives |score| into the hundreds and
/// softmax collapses to one-hot, which would hide any weighting bug.
fn rnd_small(s: &mut u64) -> f32 {
    (((lcg(s) % 4000) as f32 / 1000.0) - 2.0) * 0.02
}

/// Pack int8 `vals` (length multiple of 32) into Q8_0 blocks: 34 B = f16 scale +
/// 32 int8. Unit f16 scale (0x3C00) → dequant is the identity, so the int8 values
/// ARE the weights and a CPU oracle can be written without a dequant reference.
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

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        max_abs = max_abs.max((x - y).abs());
        max_ref = max_ref.max(x.abs());
    }
    max_abs / (max_ref + 1e-6)
}

struct Case {
    nh: usize,
    qk_nope: usize,
    qk_rope: usize,
    vhd: usize,
    kv_lora: usize,
    n_kv: usize,
    scale: f32,
    latent: Vec<f32>,
    q_nope: Vec<f32>,
    q_pe: Vec<f32>,
    k_pe: Vec<f32>,
    kb_i8: Vec<i8>,
    vb_i8: Vec<i8>,
    kb: Vec<u8>,
    vb: Vec<u8>,
}

impl Case {
    /// `small` → small-magnitude latent/q so the softmax stays non-degenerate.
    fn new(
        nh: usize,
        qk_nope: usize,
        qk_rope: usize,
        vhd: usize,
        kv_lora: usize,
        n_kv: usize,
        seed: u64,
        small: bool,
    ) -> Self {
        let mut s = seed;
        let gen = |s: &mut u64| if small { rnd_small(s) } else { rnd(s) };
        let latent: Vec<f32> = (0..n_kv * kv_lora).map(|_| gen(&mut s)).collect();
        let q_nope: Vec<f32> = (0..nh * qk_nope).map(|_| gen(&mut s)).collect();
        let q_pe: Vec<f32> = (0..nh * qk_rope).map(|_| gen(&mut s)).collect();
        let k_pe: Vec<f32> = (0..n_kv * qk_rope).map(|_| gen(&mut s)).collect();
        // k_b flat (h,l,d), d-contiguous and blocked on d: nh*kv_lora rows of qk_nope.
        let kb_i8: Vec<i8> = (0..nh * kv_lora * qk_nope)
            .map(|_| ((lcg(&mut s) % 17) as i8) - 8)
            .collect();
        // v_b flat (h,d,l), l-contiguous and blocked on l: nh*vhd rows of kv_lora.
        let vb_i8: Vec<i8> = (0..nh * vhd * kv_lora)
            .map(|_| ((lcg(&mut s) % 17) as i8) - 8)
            .collect();
        let kb = q8_bytes(&kb_i8);
        let vb = q8_bytes(&vb_i8);
        Self {
            nh,
            qk_nope,
            qk_rope,
            vhd,
            kv_lora,
            n_kv,
            scale: (qk_nope as f32 + qk_rope as f32).powf(-0.5),
            latent,
            q_nope,
            q_pe,
            k_pe,
            kb_i8,
            vb_i8,
            kb,
            vb,
        }
    }

    /// Trusted path: absorb (materializes k_abs/v_abs from latent·k_b) → row-MLA.
    /// Strides mirror `attention_decode_step_metal`'s absorb calls exactly:
    /// k_b (s_dd,s_l,s_hh) = (1, kd0, kd0·kd1) with kd0=qk_nope, kd1=kv_lora;
    /// v_b (s_dd,s_l,s_hh) = (vd0, 1, vd0·vd1) with vd0=kv_lora, vd1=vhd.
    fn run_ref(&self, d: &MetalDispatcher) -> Vec<f32> {
        let sc = d.batch_scope();
        let lat = sc.upload_f32(&self.latent);
        let ka = sc
            .encode_glm_absorb_q8_0(
                &self.kb,
                &lat,
                self.kv_lora,
                self.qk_nope,
                self.n_kv,
                self.nh,
                1,
                self.qk_nope,
                self.kv_lora * self.qk_nope,
            )
            .expect("absorb k");
        let va = sc
            .encode_glm_absorb_q8_0(
                &self.vb,
                &lat,
                self.kv_lora,
                self.vhd,
                self.n_kv,
                self.nh,
                self.kv_lora,
                1,
                self.vhd * self.kv_lora,
            )
            .expect("absorb v");
        let qn = sc.upload_f32(&self.q_nope);
        let qp = sc.upload_f32(&self.q_pe);
        let kp = sc.upload_f32(&self.k_pe);
        let o = sc
            .encode_glm_mla_attn_row(
                &qn,
                &qp,
                &ka,
                &va,
                &kp,
                self.n_kv,
                self.nh,
                self.qk_nope,
                self.qk_rope,
                self.vhd,
                self.scale,
                self.n_kv,
            )
            .expect("row-mla");
        sc.flush_and_read(&o)
    }

    /// New path: qk_lowrank (fold W_UK into Q) → mla_attn_latent (online softmax + W_UV).
    fn run_latent(&self, d: &MetalDispatcher) -> Vec<f32> {
        let sc = d.batch_scope();
        let lat = sc.upload_f32(&self.latent);
        let qn = sc.upload_f32(&self.q_nope);
        let qp = sc.upload_f32(&self.q_pe);
        let kp = sc.upload_f32(&self.k_pe);
        let qk_low = sc
            .encode_glm_qk_lowrank(&self.kb, &qn, self.nh, self.kv_lora, self.qk_nope)
            .expect("qk_lowrank");
        let o = sc
            .encode_glm_mla_attn_latent(
                &qk_low,
                &qp,
                &lat,
                &kp,
                &self.vb,
                self.n_kv,
                self.nh,
                self.kv_lora,
                self.qk_rope,
                self.vhd,
                self.scale,
            )
            .expect("mla-latent");
        sc.flush_and_read(&o)
    }

    /// Independent CPU oracle — recomputed straight from the flat-layout definition,
    /// touching NEITHER GPU kernel. Catches a wrong Q8_0 layout assumption SHARED by
    /// both GPU paths (which the mutual-agreement gate cannot see).
    fn oracle(&self) -> Vec<f32> {
        let (nh, kvl, qkn, qkr, vhd, n_kv) = (
            self.nh,
            self.kv_lora,
            self.qk_nope,
            self.qk_rope,
            self.vhd,
            self.n_kv,
        );
        let mut out = vec![0.0f32; nh * vhd];
        for h in 0..nh {
            // qk_low[l] = Σ_d k_b[h,l,d] · q_nope[h,d]
            let mut qk_low = vec![0.0f32; kvl];
            for (l, low) in qk_low.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for d in 0..qkn {
                    acc += self.kb_i8[(h * kvl + l) * qkn + d] as f32 * self.q_nope[h * qkn + d];
                }
                *low = acc;
            }
            // score[t] = scale · ( Σ_l qk_low[l]·latent[t,l] + Σ_r q_pe[h,r]·k_pe[t,r] )
            let mut score = vec![0.0f32; n_kv];
            for (t, sc) in score.iter_mut().enumerate() {
                let mut qk = 0.0f32;
                for l in 0..kvl {
                    qk += qk_low[l] * self.latent[t * kvl + l];
                }
                let mut pe = 0.0f32;
                for r in 0..qkr {
                    pe += self.q_pe[h * qkr + r] * self.k_pe[t * qkr + r];
                }
                *sc = self.scale * (qk + pe);
            }
            // two-pass softmax (the trusted formulation)
            let m = score.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = score.iter().map(|s| (s - m).exp()).collect();
            let denom: f32 = p.iter().sum();
            // lora[l] = Σ_t softmax_t · latent[t,l]
            let mut lora = vec![0.0f32; kvl];
            for t in 0..n_kv {
                let w = p[t] / denom;
                for l in 0..kvl {
                    lora[l] += w * self.latent[t * kvl + l];
                }
            }
            // out[h,d] = Σ_l lora[l] · v_b[h,d,l]
            for d in 0..vhd {
                let mut acc = 0.0f32;
                for l in 0..kvl {
                    acc += self.vb_i8[(h * vhd + d) * kvl + l] as f32 * lora[l];
                }
                out[h * vhd + d] = acc;
            }
        }
        out
    }
}

// ───────────────────────── 1. seq == 1 (online-softmax first iteration) ──────────

/// `seq == 1`: the ONLY iteration runs with `M = -INFINITY`, so `corr = exp(-INF - sc)`
/// = 0 and `lora[l] = lora[l]·0 + p·lat[l]`. This is correct ONLY because `lora[]` is
/// explicitly pre-zeroed — with garbage in it, `garbage · 0` would be NaN/inf. Also
/// pins `S == 1` exactly, so the output must be exactly W_UV·latent[0].
#[test]
fn latent_mla_seq1_matches_rowmla() {
    let d = MetalDispatcher::new().expect("metal init");
    for (nh, qkn, qkr, vhd, kvl) in [
        (2usize, 32usize, 16usize, 64usize, 32usize),
        (64, 192, 64, 128, 512),
    ] {
        let c = Case::new(nh, qkn, qkr, vhd, kvl, 1, 0xE0_5E_01 ^ (nh as u64), true);
        let r = c.run_ref(&d);
        let l = c.run_latent(&d);
        assert!(
            l.iter().all(|v| v.is_finite()),
            "seq=1 latent produced non-finite output"
        );
        let e = rel_err(&r, &l);
        eprintln!("[latent-edge] seq=1 nh={nh} kv_lora={kvl}: rel={e:.3e}");
        assert!(e < 1e-3, "seq=1 diverges: rel={e:.3e}");
    }
}

// ───────────────────────── 2. all-equal scores (corr == 1 exactly) ───────────────

/// q_nope = q_pe = 0 → `qk_low == 0` and `pe == 0` → EVERY score is exactly 0. Every
/// `corr = exp(0) = 1`, so the online rescale must be a pure no-op and the result must
/// be the UNIFORM average of the latent pushed through W_UV. Checked in CLOSED FORM
/// (not against the other GPU path), so a rescale bug cannot cancel out.
#[test]
fn latent_mla_all_equal_scores_is_uniform_mean() {
    let d = MetalDispatcher::new().expect("metal init");
    let (nh, qkn, qkr, vhd, kvl, n_kv) = (4usize, 64usize, 32usize, 48usize, 128usize, 37usize);
    let mut c = Case::new(
        nh,
        qkn,
        qkr,
        vhd,
        kvl,
        n_kv,
        0xE0_11A1_u64.wrapping_add(7),
        true,
    );
    c.q_nope.iter_mut().for_each(|v| *v = 0.0);
    c.q_pe.iter_mut().for_each(|v| *v = 0.0);

    let got = c.run_latent(&d);
    assert!(
        got.iter().all(|v| v.is_finite()),
        "all-equal scores produced non-finite output"
    );

    // closed form: lora = mean_t latent[t]; out[h,d] = Σ_l lora[l]·v_b[h,d,l]
    let mut mean = vec![0.0f32; kvl];
    for t in 0..n_kv {
        for l in 0..kvl {
            mean[l] += c.latent[t * kvl + l];
        }
    }
    mean.iter_mut().for_each(|v| *v /= n_kv as f32);
    let mut want = vec![0.0f32; nh * vhd];
    for h in 0..nh {
        for dd in 0..vhd {
            let mut acc = 0.0f32;
            for l in 0..kvl {
                acc += c.vb_i8[(h * vhd + dd) * kvl + l] as f32 * mean[l];
            }
            want[h * vhd + dd] = acc;
        }
    }
    let e = rel_err(&want, &got);
    eprintln!("[latent-edge] all-equal-scores: rel={e:.3e}");
    assert!(e < 1e-3, "all-equal scores != uniform mean: rel={e:.3e}");

    // and it must still agree with the trusted path
    let r = c.run_ref(&d);
    let e2 = rel_err(&r, &got);
    assert!(
        e2 < 1e-3,
        "all-equal scores diverges from row-MLA: rel={e2:.3e}"
    );
}

// ───────────────── 3. -INFINITY score in column 0 (KNOWN online-softmax NaN) ─────

/// A `-INFINITY` score in COLUMN 0 must be masked out, not poison the head.
///
/// Construction: `k_pe[t=0][0] = -INF` and `q_pe[h][0] = 1` (rest of q_pe zero) →
/// `pe(t=0) = -INF` for every head, while `pe(t>0) = 0`.
///
/// * Two-pass row-MLA: `maxl` comes from the finite columns, so
///   `p(t=0) = exp(-INF - finite) = 0` → column 0 correctly drops out.
/// * Online latent softmax: at `t=0`, `M = -INF` AND `sc = -INF`, so
///   `m_new = -INF` and `corr = exp(-INF - -INF) = exp(NaN) = NaN`, which
///   propagates into `S` and every `lora[l]` → the whole head is NaN.
///
/// #[ignore]d because it documents a divergence that is still PRESENT. Un-ignore it
/// together with the guard fix (skip the update when `m_new == -INFINITY`, or clamp
/// `corr`/`p` to 0 when their operand is `-INFINITY`).
#[test]
#[ignore = "documents a known -INF/online-softmax NaN divergence; un-ignore with the guard fix"]
fn latent_mla_neg_inf_first_column_must_not_nan() {
    let d = MetalDispatcher::new().expect("metal init");
    let (nh, qkn, qkr, vhd, kvl, n_kv) = (2usize, 32usize, 16usize, 64usize, 32usize, 8usize);
    let mut c = Case::new(nh, qkn, qkr, vhd, kvl, n_kv, 0xDEAD_11FF_u64 ^ 0x5, true);
    c.k_pe.iter_mut().for_each(|v| *v = 0.0);
    c.k_pe[0] = f32::NEG_INFINITY; // t=0, r=0
    c.q_pe.iter_mut().for_each(|v| *v = 0.0);
    for h in 0..nh {
        c.q_pe[h * qkr] = 1.0; // → pe(t=0) = -INF, pe(t>0) = 0
    }

    let r = c.run_ref(&d);
    assert!(
        r.iter().all(|v| v.is_finite()),
        "precondition: two-pass row-MLA must stay finite"
    );
    let l = c.run_latent(&d);
    assert!(
        l.iter().all(|v| v.is_finite()),
        "latent online softmax NaN'd on a -INF column-0 score (exp(-INF - -INF))"
    );
    let e = rel_err(&r, &l);
    assert!(e < 1e-3, "-INF column-0 diverges: rel={e:.3e}");
}

// ───────────────────────── 4. encoder guard rejections ───────────────────────────

/// `ds4_kernel_glm_mla_attn_latent` declares `threadgroup float lora[512]` while
/// `kv_lora` is a RUNTIME arg — the `kv_lora <= 512` encoder guard is the only thing
/// preventing a threadgroup-array overflow. 544 is a multiple of 32, so this pins the
/// SIZE guard specifically (not the %32 guard).
#[test]
fn latent_mla_rejects_kv_lora_over_512() {
    let d = MetalDispatcher::new().expect("metal init");
    let (nh, qkr, vhd, kvl, n_kv) = (2usize, 16usize, 32usize, 544usize, 4usize);
    assert_eq!(
        kvl % 32,
        0,
        "544 must be %32 so the SIZE guard is what fires"
    );
    let sc = d.batch_scope();
    let qk_low = sc.upload_f32(&vec![0.0f32; nh * kvl]);
    let qp = sc.upload_f32(&vec![0.0f32; nh * qkr]);
    let lat = sc.upload_f32(&vec![0.0f32; n_kv * kvl]);
    let kp = sc.upload_f32(&vec![0.0f32; n_kv * qkr]);
    let vb = q8_bytes(&vec![0i8; nh * vhd * kvl]);
    let r =
        sc.encode_glm_mla_attn_latent(&qk_low, &qp, &lat, &kp, &vb, n_kv, nh, kvl, qkr, vhd, 1.0);
    assert!(
        r.is_err(),
        "kv_lora=544 > 512 must be REJECTED (threadgroup lora[512] overflow)"
    );
    let msg = format!("{:#}", r.err().unwrap());
    assert!(
        msg.contains("512"),
        "rejection should name the 512 cap, got: {msg}"
    );
}

/// Both latent kernels index Q8_0 rows as `row_start_block = row_index · (dim/32)`,
/// which is only valid when each row starts on a 32-element block boundary — i.e.
/// `dim % 32 == 0`. A non-multiple `kv_lora` would silently misread v_b.
#[test]
fn latent_mla_rejects_kv_lora_not_multiple_of_32() {
    let d = MetalDispatcher::new().expect("metal init");
    let (nh, qkr, vhd, kvl, n_kv) = (2usize, 16usize, 32usize, 48usize, 4usize);
    assert!(
        kvl <= 512 && kvl % 32 != 0,
        "48 must clear the size guard and trip the %32 guard"
    );
    let sc = d.batch_scope();
    let qk_low = sc.upload_f32(&vec![0.0f32; nh * kvl]);
    let qp = sc.upload_f32(&vec![0.0f32; nh * qkr]);
    let lat = sc.upload_f32(&vec![0.0f32; n_kv * kvl]);
    let kp = sc.upload_f32(&vec![0.0f32; n_kv * qkr]);
    let vb = q8_bytes(&vec![0i8; nh * vhd * 64]); // oversized; guard must fire first
    let r =
        sc.encode_glm_mla_attn_latent(&qk_low, &qp, &lat, &kp, &vb, n_kv, nh, kvl, qkr, vhd, 1.0);
    assert!(
        r.is_err(),
        "kv_lora=48 (not %32) must be REJECTED (Q8_0 rows unaligned)"
    );
}

/// Same block-alignment argument for `qk_nope` in `ds4_kernel_glm_qk_lowrank`
/// (`nblk = qk_nope / 32`, truncating: qk_nope=48 → nblk=1 → reads 32 of 48 dims).
#[test]
fn qk_lowrank_rejects_qk_nope_not_multiple_of_32() {
    let d = MetalDispatcher::new().expect("metal init");
    let (nh, kvl, qkn) = (2usize, 32usize, 48usize);
    let sc = d.batch_scope();
    let qn = sc.upload_f32(&vec![0.0f32; nh * qkn]);
    let kb = q8_bytes(&vec![0i8; nh * kvl * 64]); // oversized; guard must fire first
    let r = sc.encode_glm_qk_lowrank(&kb, &qn, nh, kvl, qkn);
    assert!(
        r.is_err(),
        "qk_nope=48 (not %32) must be REJECTED (nblk truncates to 1)"
    );
}

/// Dim/shape sanity on the qk_lowrank encoder: a q_nope sized for the WRONG head count
/// must be rejected rather than read out of bounds.
#[test]
fn qk_lowrank_rejects_mismatched_q_nope() {
    let d = MetalDispatcher::new().expect("metal init");
    let (nh, kvl, qkn) = (4usize, 32usize, 32usize);
    let sc = d.batch_scope();
    let qn = sc.upload_f32(&vec![0.0f32; (nh - 1) * qkn]); // one head short
    let kb = q8_bytes(&vec![0i8; nh * kvl * qkn]);
    let r = sc.encode_glm_qk_lowrank(&kb, &qn, nh, kvl, qkn);
    assert!(r.is_err(), "undersized q_nope must be REJECTED");
}

/// Empty dims must be rejected by both encoders (seq=0 would leave the online softmax
/// at M=-INF/S=0 and emit an all-zero head instead of erroring).
#[test]
fn latent_encoders_reject_empty_dims() {
    let d = MetalDispatcher::new().expect("metal init");
    let sc = d.batch_scope();
    let qn = sc.upload_f32(&vec![0.0f32; 32]);
    let kb = q8_bytes(&vec![0i8; 32 * 32]);
    assert!(
        sc.encode_glm_qk_lowrank(&kb, &qn, 0, 32, 32).is_err(),
        "nh=0 must be rejected"
    );

    let qk_low = sc.upload_f32(&vec![0.0f32; 32]);
    let qp = sc.upload_f32(&vec![0.0f32; 16]);
    let lat = sc.upload_f32(&vec![0.0f32; 32]);
    let kp = sc.upload_f32(&vec![0.0f32; 16]);
    let vb = q8_bytes(&vec![0i8; 32 * 32]);
    // seq = 0
    let r = sc.encode_glm_mla_attn_latent(&qk_low, &qp, &lat, &kp, &vb, 0, 1, 32, 16, 32, 1.0);
    assert!(r.is_err(), "seq=0 must be rejected");
}

// ───────────────── 5. independent CPU oracle at fully asymmetric dims ────────────

/// Every dim DISTINCT and non-square (nh=3, qk_nope=64, qk_rope=32, vhd=96, kv_lora=160)
/// so a transposed / swapped stride cannot coincidentally agree. Compared against the
/// CPU oracle — this is the only check here that would catch a Q8_0 layout assumption
/// wrong in BOTH GPU paths (the mutual-agreement gate in glm5_latent_mla.rs would not).
#[test]
fn latent_mla_asymmetric_dims_matches_cpu_oracle() {
    let d = MetalDispatcher::new().expect("metal init");
    let c = Case::new(3, 64, 32, 96, 160, 23, 0x0AC1E_u64.wrapping_mul(3), true);
    let want = c.oracle();
    let got = c.run_latent(&d);
    let e = rel_err(&want, &got);
    eprintln!("[latent-edge] asymmetric-vs-oracle: rel={e:.3e}");
    assert!(
        e < 1e-3,
        "latent path diverges from CPU oracle: rel={e:.3e}"
    );

    // The trusted absorb→row-MLA path must land on the same oracle (proves the oracle,
    // and therefore the layout convention the two GPU paths share, is the right one).
    let r = c.run_ref(&d);
    let e2 = rel_err(&want, &r);
    eprintln!("[latent-edge] asymmetric-ref-vs-oracle: rel={e2:.3e}");
    assert!(
        e2 < 1e-3,
        "absorb+row-MLA diverges from CPU oracle: rel={e2:.3e}"
    );
}

/// The latent path must not depend on `seq` being large: sweep short/odd column counts
/// past the online-softmax rescale (each new max triggers a `corr != 1` rescale).
#[test]
fn latent_mla_short_seq_sweep_matches_rowmla() {
    let d = MetalDispatcher::new().expect("metal init");
    for n_kv in [1usize, 2, 3, 5, 8, 33] {
        let c = Case::new(2, 32, 16, 64, 32, n_kv, 0x5EE_D0 ^ (n_kv as u64), true);
        let r = c.run_ref(&d);
        let l = c.run_latent(&d);
        assert!(
            l.iter().all(|v| v.is_finite()),
            "n_kv={n_kv}: non-finite latent output"
        );
        let e = rel_err(&r, &l);
        eprintln!("[latent-edge] seq-sweep n_kv={n_kv}: rel={e:.3e}");
        assert!(e < 1e-3, "n_kv={n_kv} diverges: rel={e:.3e}");
    }
}
