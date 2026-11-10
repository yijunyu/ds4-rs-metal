//! V4.1's rope and its activation quantization, gated as PURE FUNCTIONS.
//!
//! Both sit mid-attention, so reaching them through the graph would mean having
//! the whole graph first. They do not need it: each is a function of one buffer
//! plus a position, so a checked-in input and the reference's own output settle
//! them on their own. The inputs here are the compressed KV latent, 512 floats,
//! dumped by `v41_layer_tap.patch` with `DS4_V41_TAP_FULL=1`.
//!
//! **Position 1, not 0.** At position 0 the rope angle is zero and the kernel is
//! the identity — the fixture's `attn_kv_roped` hash equals its `attn_kv` hash
//! there. Gating at position 0 would have passed on a kernel that did nothing.
//!
//! **Both layers, not one.** The frequency table is chosen by whether the layer
//! publishes compressed KV (`ds4_layer_compress_ratio(il) != 0`): layers 0-1 get
//! base 10000, layers 2-39 get base 160000 with a YaRN-style ramp. Layer 0 and
//! layer 2 are both here, so a port that used one table everywhere is caught
//! rather than being right for two layers out of forty.

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::{rope_frequencies, V41Bridge};
use ds4_metal::v41_gpu::fnv1a64;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

macro_rules! fixture {
    ($name:literal) => {
        floats(include_bytes!(concat!("v41_ref/rope/", $name, ".f32")))
    };
}

fn hash(v: &[f32]) -> u64 {
    fnv1a64(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

/// The fixtures must actually differ from each other, or every comparison below
/// could be satisfied by a kernel that copies its input.
#[test]
fn the_rope_fixtures_are_not_degenerate() {
    for (layer, input, roped) in [
        (0, fixture!("pos1_layer0_attn_kv"), fixture!("pos1_layer0_attn_kv_roped")),
        (2, fixture!("pos1_layer2_attn_kv"), fixture!("pos1_layer2_attn_kv_roped")),
    ] {
        assert_eq!(input.len(), 512, "layer {layer} input is not head_dim wide");
        assert_eq!(roped.len(), 512);
        assert_ne!(
            hash(&input),
            hash(&roped),
            "at layer {layer} position 1 the rope output equals its input, so this fixture \
             cannot tell a working rope from a copy. Position 0 is where that is expected, \
             not position 1."
        );
        // THE ROPE'D PART IS THE LAST 64, not the first.
        //
        // The compressed KV latent is 512 = 448 positionless + 64 rotary, the
        // MLA split, and the kernel rotates the TAIL. Measured on both
        // fixtures: every value that changes lies in [448, 512), 41 of 64 at
        // layer 0 and 33 at layer 2 (the rest happen to land on their own
        // values). Asserting the first 64 instead failed on a correct kernel.
        const ROPE_AT: usize = 448;
        assert_eq!(
            &input[..ROPE_AT],
            &roped[..ROPE_AT],
            "layer {layer}: the rope changed one of the first {ROPE_AT} values, which are the \
             positionless half of the latent"
        );
        let changed = (ROPE_AT..512).filter(|&i| input[i] != roped[i]).count();
        assert!(
            changed > 8,
            "layer {layer}: only {changed} of the last {} values changed; the rotary half was \
             not rotated",
            512 - ROPE_AT
        );
    }
    // The two layers must take DIFFERENT tables, which is the whole reason both
    // are here.
    assert_ne!(
        rope_frequencies(false),
        rope_frequencies(true),
        "the two rope frequency tables are identical, so the compressed flag does nothing"
    );
}

/// His frequency table, reproduced. Checked against values read off his own
/// formula rather than against our own code restating itself.
#[test]
fn the_rope_frequency_tables_are_his() {
    let plain = rope_frequencies(false);
    let comp = rope_frequencies(true);
    // Index 0 is `1 / base^0 = 1` for both, and the ramp leaves it alone
    // because index 0 is below the low cut, so smooth = 1 and f is unchanged.
    assert_eq!(plain[0], 1.0, "the first plain frequency is 1/base^0");
    assert_eq!(comp[0], 1.0, "the ramp must not touch index 0");
    // Plain is a clean geometric sequence in base 10000.
    for i in 0..32 {
        let want = 1.0f32 / 10000.0f32.powf(i as f32 / 32.0);
        assert_eq!(
            plain[i].to_bits(),
            want.to_bits(),
            "plain frequency {i}: {} vs {want}",
            plain[i]
        );
    }
    // The compressed table is strictly decreasing and ends up interpolated by
    // 1/16 at the top, where the ramp has fully taken over.
    for i in 1..32 {
        assert!(comp[i] < comp[i - 1], "compressed frequency {i} is not decreasing");
    }
    let bare_top = 1.0f32 / 160000.0f32.powf(31.0 / 32.0);
    let ratio = comp[31] / bare_top;
    assert!(
        (ratio - 1.0 / 16.0).abs() < 1e-3,
        "the top compressed frequency is {ratio} of the bare one, not the 1/16 the ramp \
         interpolates to"
    );
    eprintln!("rope tables: plain[1]={}, compressed[1]={}", plain[1], comp[1]);
}

#[test]
fn rope_matches_the_reference_on_both_frequency_tables() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP rope_matches_the_reference_on_both_frequency_tables: no bridge/device.");
        return;
    };
    for (layer, compressed, input, want) in [
        (0u32, false, fixture!("pos1_layer0_attn_kv"), fixture!("pos1_layer0_attn_kv_roped")),
        (2, true, fixture!("pos1_layer2_attn_kv"), fixture!("pos1_layer2_attn_kv_roped")),
    ] {
        let mut got = input.clone();
        // One head of head_dim, which is how `ds41_rope(g->kv, 1, ...)` calls it.
        bridge.rope(&mut got, 512, 1, 1, compressed, false).expect("his rope");
        assert_eq!(
            hash(&got),
            hash(&want),
            "rope at layer {layer} position 1 differs: ours {:016x}, theirs {:016x}. The \
             suspects are the frequency table (compressed = {compressed} here, which is the \
             layer's compress ratio being non-zero, NOT a property of the tensor), the \
             position, and the inverse flag.",
            hash(&got),
            hash(&want)
        );

        // The wrong table must fail, or this would not pin the layer's choice.
        let mut wrong = input.clone();
        bridge.rope(&mut wrong, 512, 1, 1, !compressed, false).expect("rope");
        assert_ne!(
            hash(&wrong),
            hash(&want),
            "layer {layer}: the other frequency table gives the same bits, so this comparison \
             does not pin which table the layer uses"
        );
        // So must the wrong position.
        let mut wrong_pos = input.clone();
        bridge.rope(&mut wrong_pos, 512, 1, 2, compressed, false).expect("rope");
        assert_ne!(hash(&wrong_pos), hash(&want), "layer {layer}: position 2 gives the same bits");
        // And position 0 must be the identity, which is why the fixture is at 1.
        let mut at_zero = input.clone();
        bridge.rope(&mut at_zero, 512, 1, 0, compressed, false).expect("rope");
        assert_eq!(
            hash(&at_zero),
            hash(&input),
            "layer {layer}: the rope at position 0 is not the identity, so the fixture's \
             position-0 rows being unchanged needs another explanation"
        );

        // The inverse flag must undo it, APPROXIMATELY. Not bit-exactly: the
        // latent arriving here is already BF16-rounded (8 significand bits,
        // values like -1.5625), and the kernel's cos/sin are f32, so a
        // rotate-then-unrotate loses more than an f32 roundtrip would. Measured
        // worst 1.95e-3 against a vector whose largest value is 2.77, i.e. 7e-4
        // relative — so the bar is relative to the vector's scale and the
        // measurement is reported rather than a tolerance being tuned until it
        // passed.
        let mut back = got.clone();
        bridge.rope(&mut back, 512, 1, 1, compressed, true).expect("inverse rope");
        let scale = input.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = back.iter().zip(&input).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            worst <= 1e-2 * scale,
            "layer {layer}: the inverse rope did not return the input (worst {worst:e} against \
             a scale of {scale}), so `inverse` is not the un-rotation the heads path applies"
        );
        // And it must actually be doing something: applying the FORWARD rope
        // twice must not return the input.
        let mut twice = got.clone();
        bridge.rope(&mut twice, 512, 1, 1, compressed, false).expect("rope");
        let fwd_twice = twice.iter().zip(&input).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            fwd_twice > 1e-2 * scale,
            "layer {layer}: applying the forward rope twice returned the input (worst \
             {fwd_twice:e}), so the inverse check above proves nothing"
        );
        eprintln!(
            "rope layer {layer}: inverse recovers the input to {worst:e} on a scale of {scale} \
             (forward twice diverges by {fwd_twice:e})"
        );
        eprintln!("rope layer {layer} position 1 matches ({}): {:016x}",
            if compressed { "base 160000 + ramp" } else { "base 10000" }, hash(&got));
    }
}

/// `ds4_gpu_dsv41_quantize(kv, 512, 1, DS4_V41_FP8_E8M0)`, the in-place
/// requantization the KV latent gets before it enters the window cache.
///
/// Lossy on purpose: the values stay f32 but carry only what FP8 E8M0 can hold,
/// which is why the cache can be read as 512 floats and still be a quantized
/// tensor. A port that skipped this would be within tolerance everywhere and
/// wrong in the cache.
#[test]
fn the_fp8_requantization_matches_the_reference() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_fp8_requantization_matches_the_reference: no bridge/device.");
        return;
    };
    for (layer, roped, want) in [
        (0u32, fixture!("pos1_layer0_attn_kv_roped"), fixture!("pos1_layer0_attn_kv_fp8")),
        (2, fixture!("pos1_layer2_attn_kv_roped"), fixture!("pos1_layer2_attn_kv_fp8")),
    ] {
        // It must actually change something, or the comparison is vacuous.
        assert_ne!(
            hash(&roped),
            hash(&want),
            "layer {layer}: the FP8 requantization left the latent unchanged in the fixture"
        );
        let mut got = roped.clone();
        // DS4_V41_FP8_E8M0 is the second format in his enum.
        bridge.quantize(&mut got, 512, 1, 1).expect("his quantize");
        assert_eq!(
            hash(&got),
            hash(&want),
            "FP8 E8M0 requantization at layer {layer} differs: ours {:016x}, theirs {:016x}",
            hash(&got),
            hash(&want)
        );
        // Idempotent: requantizing an already-quantized tensor is a no-op.
        let again = {
            let mut v = got.clone();
            bridge.quantize(&mut v, 512, 1, 1).expect("quantize");
            v
        };
        assert_eq!(hash(&again), hash(&got), "layer {layer}: FP8 requantization is not idempotent");
        // A different format must give different bits, or the format argument
        // is being ignored.
        let other = {
            let mut v = roped.clone();
            bridge.quantize(&mut v, 512, 1, 3).expect("quantize fp4 e4m3");
            v
        };
        assert_ne!(
            hash(&other),
            hash(&want),
            "layer {layer}: FP4 E4M3 gives the same bits as FP8 E8M0, so the format argument \
             does nothing"
        );
        let worst = got.iter().zip(&roped).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "fp8 layer {layer}: matches, worst absolute change from the roped latent {worst:e}"
        );
    }
}
