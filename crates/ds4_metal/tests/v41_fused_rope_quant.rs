//! A rope with the quantize after it, and a pair of each, must produce the same
//! bits fused as separately.
//!
//! These are in-place on the same buffer and the walk never looks at the value
//! between them, so the fusion is purely about where the intermediate lives.
//! It has to be bit equality: the quantize is a lossy format conversion, so a
//! tolerance would hide a rope applied twice or not at all.
//!
//! The pair form is the one that needs real care. Two tensors, four dispatches,
//! no barrier between the two chains, and a check on only one output would pass
//! while the other was wired to the wrong buffer -- so every assertion here is
//! made on BOTH tensors, and the controls perturb each separately.
//!
//! Runs without the model file: equality of two code paths does not depend on
//! the input being the model's. The shapes are V4.1's real ones (head_dim 512,
//! n_indexer_head_dim 128... the indexer's rope width, and n_head 64).

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::V41Bridge;

const HEAD_DIM: u32 = 512;
const N_HEAD: u32 = 64;
const IDX_DIM: u32 = 128;
const IDX_HEADS: u32 = 32;
const POS: u32 = 7;

fn activation(n: u32, seed: u32) -> Vec<f32> {
    let mut h = seed | 1;
    (0..n)
        .map(|_| {
            h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (h >> 8) as f32 / 16_777_216.0 - 0.5
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn fused(on: bool) {
    if on {
        std::env::remove_var("DS4_V41_FUSED_ROPE");
    } else {
        std::env::set_var("DS4_V41_FUSED_ROPE", "0");
    }
}

#[test]
fn rope_then_quantize_is_bit_identical() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    // The indexer's query: idx_heads rows of idx_dim, format 2.
    let base = activation(IDX_DIM * IDX_HEADS, 101);

    let run = |on: bool, x: &[f32]| {
        fused(on);
        let mut v = x.to_vec();
        bridge
            .rope_then_quantize(&mut v, IDX_DIM, IDX_HEADS, POS, true, false, 2)
            .expect("rope + quantize ran");
        v
    };
    let sep = run(false, &base);
    let fus = run(true, &base);
    assert_eq!(bits(&fus), bits(&sep), "the fused rope + quantize differs from the two stages");
    assert_ne!(bits(&fus), bits(&base), "the pair was a no-op on its input");
    println!("rope+quantize {} floats bit-identical, and not the identity", fus.len());

    // The position must reach the rope: a fused arm that dropped `args` would
    // otherwise agree with itself at every position.
    fused(true);
    let mut other = base.clone();
    bridge.rope_then_quantize(&mut other, IDX_DIM, IDX_HEADS, POS + 1, true, false, 2).unwrap();
    assert_ne!(bits(&other), bits(&fus), "the position changed nothing");
    println!("control: position {POS} and {} differ", POS + 1);
}

#[test]
fn the_rope_pair_is_bit_identical_on_both_tensors() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    // The attention site: q is n_head rows and is NOT quantized; kv is one row
    // and is, in format 1.
    let q0 = activation(HEAD_DIM * N_HEAD, 202);
    let kv0 = activation(HEAD_DIM, 303);

    let run = |on: bool, q: &[f32], kv: &[f32]| {
        fused(on);
        let (mut a, mut b) = (q.to_vec(), kv.to_vec());
        bridge
            .rope_pair_then_quantize(
                &mut a, HEAD_DIM, N_HEAD, None, &mut b, HEAD_DIM, 1, Some(1), POS, true, false,
            )
            .expect("the rope pair ran");
        (a, b)
    };

    let (qs, kvs) = run(false, &q0, &kv0);
    let (qf, kvf) = run(true, &q0, &kv0);
    assert_eq!(bits(&qf), bits(&qs), "the fused Q differs from the separate stages");
    assert_eq!(bits(&kvf), bits(&kvs), "the fused KV differs from the separate stages");
    assert_ne!(bits(&qf), bits(&q0), "Q was left untouched");
    assert_ne!(bits(&kvf), bits(&kv0), "KV was left untouched");
    println!("pair: Q {} and KV {} both bit-identical", qf.len(), kvf.len());

    // Each tensor must be independently live. Without this, one of the two
    // chains could be writing into the other's buffer and the test would pass.
    let mut q1 = q0.clone();
    q1[777] += 0.25;
    let (qa, kva) = run(true, &q1, &kv0);
    assert_ne!(bits(&qa), bits(&qf), "perturbing Q changed nothing");
    assert_eq!(bits(&kva), bits(&kvf), "perturbing Q reached KV: the buffers are crossed");
    let mut kv1 = kv0.clone();
    kv1[300] += 0.25;
    let (qb, kvb) = run(true, &q0, &kv1);
    assert_eq!(bits(&qb), bits(&qf), "perturbing KV reached Q: the buffers are crossed");
    assert_ne!(bits(&kvb), bits(&kvf), "perturbing KV changed nothing");
    println!("control: Q and KV each move only their own output");

    // The indexer site: BOTH quantized, different widths and formats.
    let ik0 = activation(IDX_DIM, 404);
    let lat0 = activation(HEAD_DIM, 505);
    let run2 = |on: bool| {
        fused(on);
        let (mut a, mut b) = (ik0.clone(), lat0.clone());
        bridge
            .rope_pair_then_quantize(
                &mut a, IDX_DIM, 1, Some(2), &mut b, HEAD_DIM, 1, Some(3), POS, true, false,
            )
            .expect("the indexer rope pair ran");
        (a, b)
    };
    let (ia, la) = run2(false);
    let (ib, lb) = run2(true);
    assert_eq!(bits(&ib), bits(&ia), "the fused indexer key differs");
    assert_eq!(bits(&lb), bits(&la), "the fused latent differs");
    // Format 3 blocks at 16 and format 2 at 32, so a shared block size would
    // show up here and nowhere else.
    println!("indexer pair: key {} (fmt 2) and latent {} (fmt 3) bit-identical", ib.len(), lb.len());
}

#[test]
fn the_fused_forms_refuse_what_the_separate_ones_refuse() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    fused(true);
    let mut v = activation(32, 1);
    let e = bridge.rope_then_quantize(&mut v, 32, 1, POS, true, false, 2).expect_err("width 32 is under the 64 his host refuses below");
    println!("refused: {e}");
    let mut a = activation(HEAD_DIM, 2);
    let mut b = activation(HEAD_DIM, 3);
    let e = bridge.rope_pair_then_quantize(&mut a, HEAD_DIM, 1, Some(0), &mut b, HEAD_DIM, 1, None, POS, true, false).expect_err("format 0 is BF16, which takes another kernel");
    println!("refused: {e}");
}
