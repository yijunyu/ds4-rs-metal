//! The IQ2_XS fused arms are ours alone.
//!
//! The round-6 rollback left one hypothesis open: perhaps the name resolved to
//! the reference library and our host argument layout fed his kernel. It does
//! not -- the reference has neither IQ2_XS arm -- so the output change came from
//! our own MSL, and a kernel-vs-CPU gate is the next step, not an argument-layout
//! fix.
#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::V41Bridge;

#[test]
fn iq2xs_fused_arms_are_not_in_the_reference() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("SKIP: no bridge/device: {e}");
            return;
        }
    };
    for name in [
        "kernel_mul_mv_id_iq2_xs_pair_swiglu_f32",
        "kernel_mul_mv_id_iq2_xs_sum6_f32",
    ] {
        assert!(
            !bridge.antirez_has(name),
            "the reference unexpectedly has {name}; the round-6 divergence could be a \
             source-selection/argument-layout problem after all"
        );
    }
}
