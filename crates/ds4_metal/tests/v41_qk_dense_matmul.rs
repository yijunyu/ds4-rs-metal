//! `matmul_q5_k` / `matmul_q6_k` on the bridge, against the loader's decode.
//!
//! The kernels themselves are gated in `mlir_to_msl_tests` at five V4.1 shapes.
//! What this adds is the bridge: the binding order, the row stride, the
//! dispatch geometry and the pipeline lookup, none of which that gate exercises
//! because it drives the kernel directly.
//!
//! These are the last two types in V4.1-1017-UD-IQ1_S's 122.37 GB backbone —
//! 4.93 GB of Q6_K across 27 layers' attention, the shared expert, `engram_kv`
//! and the LM head, and 1.13 GB of Q5_K across the other 13 layers' attention.
#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::{dequant_q5_k, dequant_q6_k};
use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

const QK_K: usize = 256;

struct Rng(u64);
impl Rng {
    fn n(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn unit(&mut self) -> f32 { (self.n() as f32 / u32::MAX as f32) * 2.0 - 1.0 }
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = (b & 0x7f_ffff) >> 13;
    if e <= 0 { return sign; }
    if e >= 31 { e = 30; }
    sign | ((e as u16) << 10) | m as u16
}

/// `d` sits at the start for q5_K (with `dmin`) and at the END for q6_K, so the
/// shaped bytes differ even though the payload is random for both.
fn make_blocks(rng: &mut Rng, ty: GgmlType, n: usize) -> Vec<u8> {
    let blk = ty.type_size();
    let mut v = vec![0u8; n * blk];
    for b in v.chunks_mut(blk) {
        match ty {
            GgmlType::Q5_K => {
                b[0..2].copy_from_slice(&f32_to_f16(0.02 + 0.01 * rng.unit().abs()).to_le_bytes());
                b[2..4].copy_from_slice(&f32_to_f16(0.01 * rng.unit()).to_le_bytes());
                for i in 4..blk { b[i] = (rng.n() & 0xff) as u8; }
            }
            GgmlType::Q6_K => {
                for i in 0..blk - 2 { b[i] = (rng.n() & 0xff) as u8; }
                b[blk - 2..blk]
                    .copy_from_slice(&f32_to_f16(0.02 + 0.01 * rng.unit().abs()).to_le_bytes());
            }
            other => panic!("not a K-quant this test makes: {other:?}"),
        }
    }
    v
}

fn cpu(w: &[u8], ty: GgmlType, in_dim: usize, out_dim: usize, x: &[f32]) -> Vec<f64> {
    let row = in_dim / QK_K * ty.type_size();
    let dq: fn(&[u8]) -> Vec<f32> =
        if ty == GgmlType::Q5_K { dequant_q5_k } else { dequant_q6_k };
    (0..out_dim)
        .map(|r| {
            dq(&w[r * row..(r + 1) * row])
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum()
        })
        .collect()
}

fn worst(g: &[f32], c: &[f64]) -> f64 {
    let s = c.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-30);
    g.iter().zip(c).fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs() / s))
}

/// The real roles, smallest first so a failure reports the cheapest case.
const SHAPES: &[(&str, u32, u32)] =
    &[("attn_kv", 5120, 512), ("attn_q_a", 5120, 1280), ("ffn_gate_shexp", 5120, 2304)];

fn check(bridge: &V41Bridge, ty: GgmlType, kind: PlainWeight) {
    for (role, in_dim, out_dim) in SHAPES {
        let mut r = Rng(0xa5a5_1234_dead_beef ^ (*out_dim as u64) ^ ty.type_size() as u64);
        let n = (*in_dim as usize / QK_K) * *out_dim as usize;
        let w = make_blocks(&mut r, ty, n);
        let x: Vec<f32> = (0..*in_dim).map(|_| r.unit() * 0.1).collect();
        let want = cpu(&w, ty, *in_dim as usize, *out_dim as usize, &x);

        let direct = match ty {
            GgmlType::Q5_K => bridge.matmul_q5_k(&w, *in_dim, *out_dim, &x),
            _ => bridge.matmul_q6_k(&w, *in_dim, *out_dim, &x),
        }
        .expect("the K-quant matvec");
        let e = worst(&direct, &want);
        eprintln!("{ty:?} {role:16} {in_dim}x{out_dim}  worst rel {e:.3e}");
        assert!(e < 1e-3, "{ty:?} at {role} diverges: {e:.3e}");
        assert!(
            direct.iter().any(|v| *v != 0.0 && v.is_finite()),
            "{ty:?} at {role} produced nothing finite and non-zero"
        );

        // `matmul_plain` must route to the same place, or a caller picking by
        // type would get a different answer from one naming the method.
        let via_plain =
            bridge.matmul_plain(&w, kind, *in_dim, *out_dim, &x).expect("via matmul_plain");
        assert_eq!(via_plain, direct, "{ty:?} at {role}: matmul_plain routed elsewhere");

        // The rounded variant must round rather than silently pass through: a
        // BF16 round clears the low 16 bits of every f32 it touches.
        let rounded = bridge
            .matmul_plain_round(&w, kind, *in_dim, *out_dim, &x)
            .expect("via matmul_plain_round");
        assert!(
            rounded.iter().all(|v| v.to_bits() & 0xffff == 0),
            "{ty:?} at {role}: matmul_plain_round left unrounded mantissa bits"
        );
        // And it must still be the same number to BF16's precision.
        let re = worst(&rounded, &want);
        assert!(re < 1e-2, "{ty:?} at {role}: the rounded result diverges: {re:.3e}");
    }
}

#[test]
fn the_k_quant_dense_matvecs_match_the_loaders_decode() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    check(&bridge, GgmlType::Q6_K, PlainWeight::Q6_K);
    check(&bridge, GgmlType::Q5_K, PlainWeight::Q5_K);
}

/// Wrong-sized inputs must be refused rather than read past the buffer.
#[test]
fn mismatched_shapes_are_refused() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    let mut r = Rng(7);
    let w = make_blocks(&mut r, GgmlType::Q6_K, (5120 / QK_K) * 64);
    let x: Vec<f32> = (0..5120).map(|_| r.unit()).collect();
    assert!(bridge.matmul_q6_k(&w, 5120, 64, &x[..5119]).is_err(), "short input accepted");
    assert!(bridge.matmul_q6_k(&w[..w.len() - 1], 5120, 64, &x).is_err(), "short weight accepted");
    assert!(bridge.matmul_q6_k(&w, 5121, 64, &x).is_err(), "ragged in_dim accepted");
    // The happy case still works, so the three above are not passing because
    // everything fails.
    assert!(bridge.matmul_q6_k(&w, 5120, 64, &x).is_ok(), "the valid call was refused too");
}
