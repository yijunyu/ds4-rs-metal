//! `ds41_attention_output` as one command buffer must produce the same bits as
//! the three stages it replaces.
//!
//! The chain is the inverse rope, the low-rank projection and the output
//! projection. It is strictly linear, so unlike the HC prologue there is no
//! independence to check -- what there IS to check is that both of its outputs
//! are right, because the walk taps `low` as well as `block`, and that the two
//! low-rank arms (his fused Q8_0 kernel and the grouped block-diagonal
//! fallback) each still agree with themselves when chained.
//!
//! 32768 head floats stop making a round trip here, which is the largest single
//! activation in the walk; if the fused arm read a stale `heads` the output
//! would still be plausible, so the controls require a perturbation of `heads`
//! to reach BOTH outputs and a perturbation of the output weight to reach only
//! `block`.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_metal::v41_bridge::{AttnOutLow, PlainWeight, V41Bridge};

const HEAD_DIM: u32 = 512;
const N_HEAD: u32 = 64;
const GROUP_DIM: usize = 4096; // n_head * head_dim / n_out_group
const RANK: usize = 1024; // n_lora_o
const GROUPS: usize = 8; // n_out_group
const D: u32 = 5120;
const POS: u32 = 5;
const Q8_BLOCK: usize = 34;
const QK_K: usize = 256;
const Q6_K_BYTES: usize = 210;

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

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = (b & 0x7f_ffff) >> 13;
    if e <= 0 {
        return sign;
    }
    if e >= 31 {
        e = 30;
    }
    sign | ((e as u16) << 10) | m as u16
}

/// `GROUPS * RANK` rows of `GROUP_DIM` Q8_0 weights, group-major.
fn q8_weight(rng: &mut Rng) -> Vec<u8> {
    let row_bytes = GROUP_DIM / 32 * Q8_BLOCK;
    let mut v = vec![0u8; GROUPS * RANK * row_bytes];
    for blk in v.chunks_mut(Q8_BLOCK) {
        blk[0..2].copy_from_slice(&f32_to_f16(0.01 + 0.005 * rng.unit().abs()).to_le_bytes());
        for i in 2..Q8_BLOCK {
            blk[i] = (rng.n() & 0xff) as u8;
        }
    }
    v
}

/// The same shape in Q6_K. The super-block scale is a small positive f16 and
/// the per-16 scales are int8, so every dequantised value is finite -- which
/// matters, because a bit comparison cannot survive a NaN.
fn q6k_weight(rng: &mut Rng) -> Vec<u8> {
    let row_bytes = GROUP_DIM / QK_K * Q6_K_BYTES;
    let mut v = vec![0u8; GROUPS * RANK * row_bytes];
    for blk in v.chunks_mut(Q6_K_BYTES) {
        for i in 0..208 {
            blk[i] = (rng.n() & 0xff) as u8;
        }
        blk[208..210].copy_from_slice(&f32_to_f16(0.002 + 0.001 * rng.unit().abs()).to_le_bytes());
    }
    v
}

fn f32_weight(rows: u32, cols: u32, rng: &mut Rng) -> Vec<u8> {
    let mut v = Vec::with_capacity(rows as usize * cols as usize * 4);
    for _ in 0..rows as usize * cols as usize {
        v.extend_from_slice(&(rng.unit() * 0.02).to_le_bytes());
    }
    v
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn fused(on: bool) {
    if on {
        std::env::remove_var("DS4_V41_FUSED_ATTN_OUT");
    } else {
        std::env::set_var("DS4_V41_FUSED_ATTN_OUT", "0");
    }
}

fn finite(name: &str, v: &[f32]) {
    assert!(v.iter().all(|f| f.is_finite()), "{name} is not all finite");
    assert!(v.iter().any(|f| *f != 0.0), "{name} is all zeros");
}

#[test]
fn the_fused_q8_arm_is_bit_identical() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let mut rng = Rng(0x5eed_1017);
    let aw = q8_weight(&mut rng);
    let bw = f32_weight((GROUPS * RANK) as u32, D, &mut rng);
    let heads0: Vec<f32> = (0..HEAD_DIM * N_HEAD).map(|_| rng.unit()).collect();

    let run = |on: bool, heads: &[f32], bw: &[u8]| {
        fused(on);
        let mut h = heads.to_vec();
        bridge
            .attention_output_chain(
                &mut h,
                HEAD_DIM,
                N_HEAD,
                POS,
                true,
                AttnOutLow::FusedQ8 {
                    weight: &aw,
                    group_dim: GROUP_DIM as u32,
                    rank: RANK as u32,
                    n_groups: GROUPS as u32,
                },
                bw,
                PlainWeight::F32,
                (GROUPS * RANK) as u32,
                D,
                )
            .expect("the attention-output chain ran")
    };

    let (ls, bs) = run(false, &heads0, &bw);
    let (lf, bf) = run(true, &heads0, &bw);
    finite("low", &lf);
    finite("block", &bf);
    assert_eq!(lf.len(), GROUPS * RANK);
    assert_eq!(bf.len(), D as usize);
    assert_eq!(bits(&lf), bits(&ls), "the fused LOW differs from the three stages");
    assert_eq!(bits(&bf), bits(&bs), "the fused BLOCK differs from the three stages");
    println!("Q8_0 arm: low {} and block {} bit-identical", lf.len(), bf.len());

    // `heads` never reaches the host in the fused path, so a stale read would
    // still look plausible. It must reach both outputs.
    let mut h2 = heads0.clone();
    h2[20000] += 0.5;
    let (l2, b2) = run(true, &h2, &bw);
    assert_ne!(bits(&l2), bits(&lf), "perturbing heads left LOW alone");
    assert_ne!(bits(&b2), bits(&bf), "perturbing heads left BLOCK alone");

    // The output weight is downstream of low, so it must reach block ONLY.
    let mut bw2 = bw.clone();
    bw2[4 * 1234..4 * 1234 + 4].copy_from_slice(&0.3f32.to_le_bytes());
    let (l3, b3) = run(true, &heads0, &bw2);
    assert_eq!(bits(&l3), bits(&lf), "the output weight reached LOW: the chain is mis-ordered");
    assert_ne!(bits(&b3), bits(&bf), "the output weight left BLOCK alone");
    println!("control: heads moves both, the output weight moves only block");
}

#[test]
fn the_grouped_k_quant_arm_is_bit_identical() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let mut rng = Rng(0xfeed_41_41);
    let aw = q6k_weight(&mut rng);
    let bw = f32_weight((GROUPS * RANK) as u32, D, &mut rng);
    let heads0: Vec<f32> = (0..HEAD_DIM * N_HEAD).map(|_| rng.unit()).collect();

    let run = |on: bool| {
        fused(on);
        let mut h = heads0.clone();
        bridge
            .attention_output_chain(
                &mut h,
                HEAD_DIM,
                N_HEAD,
                POS,
                true,
                AttnOutLow::Grouped {
                    weight: &aw,
                    ty: GgmlType::Q6_K,
                    groups: GROUPS as u32,
                    group_dim: GROUP_DIM as u32,
                    rank: RANK as u32,
                },
                &bw,
                PlainWeight::F32,
                (GROUPS * RANK) as u32,
                D,
            )
            .expect("the grouped chain ran")
    };
    let (ls, bs) = run(false);
    let (lf, bf) = run(true);
    finite("grouped low", &lf);
    finite("grouped block", &bf);
    assert_eq!(bits(&lf), bits(&ls), "the fused grouped LOW differs");
    assert_eq!(bits(&bf), bits(&bs), "the fused grouped BLOCK differs");
    println!("Q6_K grouped arm: low {} and block {} bit-identical", lf.len(), bf.len());
}

#[test]
fn a_low_output_that_does_not_feed_the_output_projection_is_refused() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let mut rng = Rng(7);
    let aw = q8_weight(&mut rng);
    let bw = f32_weight(64, D, &mut rng);
    let mut h: Vec<f32> = (0..HEAD_DIM * N_HEAD).map(|_| rng.unit()).collect();
    fused(true);
    let e = bridge
        .attention_output_chain(
            &mut h,
            HEAD_DIM,
            N_HEAD,
            POS,
            true,
            AttnOutLow::FusedQ8 {
                weight: &aw,
                group_dim: GROUP_DIM as u32,
                rank: RANK as u32,
                n_groups: GROUPS as u32,
            },
            &bw,
            PlainWeight::F32,
            64,
            D,
        )
        .expect_err("8192 low outputs do not feed a 64-input projection");
    println!("refused: {e}");
}
