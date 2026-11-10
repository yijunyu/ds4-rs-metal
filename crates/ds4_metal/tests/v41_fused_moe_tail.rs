//! The MoE block's BF16 round and the HC expand after it, as one command
//! buffer, must produce the same bits as the two it replaces.
//!
//! Both outputs are returned -- the walk taps the rounded block and carries the
//! expanded residual into the next layer -- so both are checked. The round is in
//! place on the block buffer and the expand reads that same buffer afterwards,
//! which is the one ordering this could get wrong: an expand encoded before the
//! round would read unrounded values and still look entirely plausible. The
//! control for that is that the rounded block must differ from the raw input
//! AND the residual must be the one computed from the rounded values.

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::V41Bridge;

const D: u32 = 5120;
const HC: u32 = 4;
const MIX_HC: usize = 24;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The reference's own layer-1 residual, four lanes of 5120.
fn residual() -> Vec<f32> {
    floats(include_bytes!("v41_ref/index/pos0_layer1_residual.f32"))
}

fn block(seed: u32) -> Vec<f32> {
    let mut h = seed | 1;
    (0..D)
        .map(|_| {
            h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((h >> 8) as f32 / 16_777_216.0 - 0.5) * 0.1
        })
        .collect()
}

fn split() -> Vec<f32> {
    (0..MIX_HC).map(|i| 0.1 + ((i % 7) as f32) / 20.0).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn run(bridge: &V41Bridge, on: bool, b: &[f32]) -> (Vec<f32>, Vec<f32>) {
    if on {
        std::env::remove_var("DS4_V41_FUSED_MOE_TAIL");
    } else {
        std::env::set_var("DS4_V41_FUSED_MOE_TAIL", "0");
    }
    bridge.round_then_expand(b, &residual(), &split(), D, HC).expect("the MoE tail ran")
}

#[test]
fn the_moe_tail_is_bit_identical_on_both_outputs() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let b0 = block(909);
    let (rs, es) = run(&bridge, false, &b0);
    let (rf, ef) = run(&bridge, true, &b0);
    assert_eq!(rf.len(), D as usize);
    assert_eq!(ef.len(), (D * HC) as usize);
    assert_eq!(bits(&rf), bits(&rs), "the fused ROUNDED BLOCK differs");
    assert_eq!(bits(&ef), bits(&es), "the fused RESIDUAL differs");
    println!("moe tail: block {} and residual {} bit-identical", rf.len(), ef.len());

    // The round must actually have run in place before the expand read it.
    assert_ne!(bits(&rf), bits(&b0), "the BF16 round was a no-op on the block");
    // And the expand must have read the ROUNDED block, not the raw one: expand
    // the rounded block explicitly and require agreement.
    std::env::remove_var("DS4_V41_FUSED_MOE_TAIL");
    let from_rounded = bridge.hc_expand_split(&rf, &residual(), &split(), D, HC, true).unwrap();
    assert_eq!(
        bits(&ef),
        bits(&from_rounded),
        "the expand read the UNROUNDED block: the two dispatches are out of order"
    );
    println!("control: the round ran in place and the expand read the rounded values");

    // The block must reach the residual at all.
    let (_, e2) = run(&bridge, true, &block(111));
    assert_ne!(bits(&e2), bits(&ef), "the block did not reach the residual");
}

#[test]
fn a_mismatched_split_width_is_refused() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    std::env::remove_var("DS4_V41_FUSED_MOE_TAIL");
    let e = bridge
        .round_then_expand(&block(1), &residual(), &[0.5; 8], D, HC)
        .expect_err("8 split floats is not a 24-wide row");
    println!("refused: {e}");
}
