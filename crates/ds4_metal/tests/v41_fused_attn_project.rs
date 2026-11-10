//! `ds41_attention_project` plus its ropes, as one command buffer, must produce
//! the same bits as the four it replaces.
//!
//! Eight dispatches, two branches, three outputs. The structure is what the
//! controls are aimed at:
//!
//! ```text
//!   norm ──> q_a ──> qr_raw ──> norm ──> qr ──> q_b ──> q ──> rope
//!        └─> kv  ──> kv_raw ──> norm ──> kv ──> rope ──> quantize
//! ```
//!
//! The two branches share only `norm`. So a weight in one branch must move that
//! branch's outputs and leave the other's alone -- which is the thing that
//! would break if the two branches' buffers were crossed, and which checking
//! only the final `q` could never see. `qr` is checked on its own too, because
//! the walk taps it and the indexer reads it, so it is a real output rather
//! than an intermediate.

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

const D: u32 = 5120;
const N_LORA_Q: u32 = 1280;
const N_HEAD: u32 = 64;
const HEAD_DIM: u32 = 512;
const POS: u32 = 3;
const EPS: f32 = 1e-20;
const KV_FP8: u32 = 1;

struct Rng(u64);
impl Rng {
    fn n(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.n() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn f32_weight(rows: u32, cols: u32, rng: &mut Rng) -> Vec<u8> {
    let mut v = Vec::with_capacity(rows as usize * cols as usize * 4);
    for _ in 0..rows as usize * cols as usize {
        v.extend_from_slice(&(rng.unit() * 0.02).to_le_bytes());
    }
    v
}

fn norm_w(n: u32, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| 0.6 + 0.4 * rng.unit().abs()).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn fused(on: bool) {
    if on {
        std::env::remove_var("DS4_V41_FUSED_PROJECT");
    } else {
        std::env::set_var("DS4_V41_FUSED_PROJECT", "0");
    }
}

struct Fixture {
    qa: Vec<u8>,
    qan: Vec<f32>,
    qb: Vec<u8>,
    kv: Vec<u8>,
    kvn: Vec<f32>,
    norm: Vec<f32>,
}

fn fixture() -> Fixture {
    let mut rng = Rng(0x4141_1017);
    Fixture {
        qa: f32_weight(D, N_LORA_Q, &mut rng),
        qan: norm_w(N_LORA_Q, &mut rng),
        qb: f32_weight(N_LORA_Q, N_HEAD * HEAD_DIM, &mut rng),
        kv: f32_weight(D, HEAD_DIM, &mut rng),
        kvn: norm_w(HEAD_DIM, &mut rng),
        norm: (0..D).map(|_| rng.unit()).collect(),
    }
}

fn run(bridge: &V41Bridge, on: bool, f: &Fixture) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    fused(on);
    let p = PlainWeight::F32;
    bridge
        .attention_project_chain(
            &f.norm, &f.qa, p, &f.qan, &f.qb, p, &f.kv, p, &f.kvn, D, N_LORA_Q, N_HEAD, HEAD_DIM,
            POS, true, EPS, KV_FP8,
        )
        .expect("the attention-projection chain ran")
}

#[test]
fn the_projection_phase_is_bit_identical_on_all_three_outputs() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let f = fixture();
    let (qrs, qs, kvs) = run(&bridge, false, &f);
    let (qrf, qf, kvf) = run(&bridge, true, &f);
    assert_eq!(qrf.len(), N_LORA_Q as usize);
    assert_eq!(qf.len(), (N_HEAD * HEAD_DIM) as usize);
    assert_eq!(kvf.len(), HEAD_DIM as usize);
    for (name, a, b) in [("qr", &qrf, &qrs), ("q", &qf, &qs), ("kv", &kvf, &kvs)] {
        assert!(a.iter().all(|v| v.is_finite()), "{name} is not all finite");
        assert!(a.iter().any(|v| *v != 0.0), "{name} is all zeros");
        assert_eq!(bits(a), bits(b), "the fused {name} differs from the four stages");
    }
    println!("projection phase: qr {} q {} kv {} all bit-identical", qrf.len(), qf.len(), kvf.len());
}

#[test]
fn the_two_branches_do_not_cross() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let f = fixture();
    let (qr0, q0, kv0) = run(&bridge, true, &f);

    // A Q-branch weight: must move qr and q, and NOT kv.
    let mut g = fixture();
    g.qa[4 * 999..4 * 999 + 4].copy_from_slice(&0.4f32.to_le_bytes());
    let (qr1, q1, kv1) = run(&bridge, true, &g);
    assert_ne!(bits(&qr1), bits(&qr0), "attn_q_a left qr alone");
    assert_ne!(bits(&q1), bits(&q0), "attn_q_a left q alone");
    assert_eq!(bits(&kv1), bits(&kv0), "attn_q_a reached kv: the branches are crossed");

    // A KV-branch weight: must move kv ONLY.
    let mut h = fixture();
    h.kv[4 * 777..4 * 777 + 4].copy_from_slice(&0.4f32.to_le_bytes());
    let (qr2, q2, kv2) = run(&bridge, true, &h);
    assert_eq!(bits(&qr2), bits(&qr0), "attn_kv reached qr: the branches are crossed");
    assert_eq!(bits(&q2), bits(&q0), "attn_kv reached q: the branches are crossed");
    assert_ne!(bits(&kv2), bits(&kv0), "attn_kv left kv alone");
    println!("control: each branch's weight moves only its own outputs");

    // attn_q_b is downstream of qr, so it must move q and NOT qr.
    let mut k = fixture();
    k.qb[4 * 555..4 * 555 + 4].copy_from_slice(&0.4f32.to_le_bytes());
    let (qr3, q3, _) = run(&bridge, true, &k);
    assert_eq!(bits(&qr3), bits(&qr0), "attn_q_b reached qr: the chain is mis-ordered");
    assert_ne!(bits(&q3), bits(&q0), "attn_q_b left q alone");

    // The position reaches both ropes.
    fused(true);
    let p = PlainWeight::F32;
    let (_, q4, kv4) = bridge
        .attention_project_chain(
            &f.norm, &f.qa, p, &f.qan, &f.qb, p, &f.kv, p, &f.kvn, D, N_LORA_Q, N_HEAD, HEAD_DIM,
            POS + 1, true, EPS, KV_FP8,
        )
        .unwrap();
    assert_ne!(bits(&q4), bits(&q0), "the position left q's rope alone");
    assert_ne!(bits(&kv4), bits(&kv0), "the position left kv's rope alone");
    println!("control: attn_q_b moves q not qr, and the position reaches both ropes");
}

#[test]
fn a_mismatched_norm_width_is_refused() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let f = fixture();
    fused(true);
    let p = PlainWeight::F32;
    let e = bridge
        .attention_project_chain(
            &f.norm, &f.qa, p, &[1.0; 8], &f.qb, p, &f.kv, p, &f.kvn, D, N_LORA_Q, N_HEAD,
            HEAD_DIM, POS, true, EPS, KV_FP8,
        )
        .expect_err("8 q_a norm weights is not n_lora_q");
    println!("refused: {e}");
}
