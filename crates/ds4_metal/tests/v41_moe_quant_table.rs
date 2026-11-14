//! The per-layer MoE quant table must agree with the loader and with the
//! kernels that actually exist.
//!
//! `gguf.rs` states the rule this enforces: *"Widen a set here only after adding
//! the matching kernel arm there, or the model will load and then bail
//! mid-decode."* It also records what that costs — accepting a type the kernels
//! cannot run is how Laguna produced "no finite logit (NaN/Inf)": a q6_K tensor
//! reached a q4_K kernel and the failure surfaced at the sampler, pointing away
//! from its cause.
//!
//! So the agreement is checked here rather than relied on. These tests need no
//! GPU: they read the baked kernel source and the loader's block layout.

use ds4_engine::gguf::GgmlType;
use ds4_metal::v41_bridge::{ours_name, MoeExpertQuant};

/// Every expert quant combination V4.1-1017-UD-IQ1_S presents, per its tensor
/// table: IQ1_S throughout in layers 0-19, IQ1_S gate/up with an IQ2_XXS down in
/// 20-29 and 35-38, IQ2_XXS throughout in 30-34 and 39.
const UD_IQ1_S_LAYERS: &[(GgmlType, GgmlType)] = &[
    (GgmlType::IQ1_S, GgmlType::IQ1_S),
    (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
    (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
];

/// The 0731 / Q2-imatrix recipe, which must keep working unchanged.
const Q2_IMATRIX: (GgmlType, GgmlType) = (GgmlType::IQ2_XXS, GgmlType::Q2_K);

/// Every gate/up arm `pair_kernel` accepts, and every down arm `sum6_kernel`
/// accepts, crossed.
///
/// This is deliberately *not* the set of combinations V4.1-1017-UD-IQ1_S
/// actually ships. Covering only the shipped combinations is what let IQ1_S sit
/// "named since the emitter arm landed, defined nowhere": the one combination
/// that was broken was also the one combination nothing checked. Crossing the
/// two arm lists means a newly named arm is exercised the moment it is added,
/// before any checkpoint uses it.
const PAIR_ARMS: &[GgmlType] = &[
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_XXS,
];

const SUM6_ARMS: &[GgmlType] = &[
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_XXS,
    GgmlType::Q2_K,
];

fn combos() -> Vec<(GgmlType, GgmlType)> {
    let mut v: Vec<(GgmlType, GgmlType)> = PAIR_ARMS
        .iter()
        .flat_map(|g| SUM6_ARMS.iter().map(move |d| (*g, *d)))
        .collect();
    for extra in UD_IQ1_S_LAYERS.iter().chain(std::iter::once(&Q2_IMATRIX)) {
        if !v.contains(extra) {
            v.push(*extra);
        }
    }
    v
}

#[test]
fn every_accepted_combination_names_a_kernel_the_library_actually_has() {
    let src = ds4_metal::v41_source::v41_emitted_source();
    assert!(
        !src.is_empty(),
        "the emitted V4.1 library is empty; regenerate with \
         V41_REGEN=1 cargo test -p mlir_to_msl_tests --test v41_emitted_current"
    );
    for (gate_up, down) in combos() {
        let q = MoeExpertQuant { gate_up, down };
        let (pair, _) = q.pair_kernel(5120).unwrap_or_else(|e| {
            panic!("{gate_up:?} gate/up has no kernel: {e}")
        });
        let (sum6, _) = q.sum6_kernel(2304).unwrap_or_else(|e| {
            panic!("{down:?} down has no kernel: {e}")
        });
        for name in [pair, sum6] {
            let entry = format!("kernel void {}(", ours_name(name));
            assert!(
                src.contains(&entry),
                "{gate_up:?}/{down:?} resolves to `{name}`, which the emitted library \
                 does not define -- the model would load and bail mid-decode"
            );
        }
    }
}

#[test]
fn the_row_strides_are_the_loaders_and_not_a_second_copy() {
    // The literals this replaced, kept as the regression they are: a gate row
    // of 5120 IQ2_XXS weights was `(5120/256)*66` and a down row of 2304 Q2_K
    // weights `(2304/256)*84`, both written into the bridge by hand.
    let iq2 = MoeExpertQuant { gate_up: GgmlType::IQ2_XXS, down: GgmlType::Q2_K };
    assert_eq!(iq2.pair_kernel(5120).unwrap().1, (5120 / 256) * 66);
    assert_eq!(iq2.sum6_kernel(2304).unwrap().1, (2304 / 256) * 84);

    // And the IQ1_S ones, which are what the new arms read: 50 B per 256.
    let iq1 = MoeExpertQuant { gate_up: GgmlType::IQ1_S, down: GgmlType::IQ1_S };
    assert_eq!(iq1.pair_kernel(5120).unwrap().1, (5120 / 256) * 50);
    assert_eq!(iq1.sum6_kernel(2304).unwrap().1, (2304 / 256) * 50);

    // Derived from the loader, so these agree by construction rather than by
    // two people writing the same number. Q2_K is in the list even though it is
    // a down-only type here: the stride does not care which kernel reads it.
    for ty in [GgmlType::IQ1_S, GgmlType::IQ2_XXS, GgmlType::Q2_K] {
        assert_eq!(
            MoeExpertQuant::row_bytes(ty, 5120).unwrap(),
            5120 / ty.block_size() as u64 * ty.type_size() as u64,
            "{ty:?} stride is not the loader's"
        );
    }
}

/// A type with no arm must be refused where the model loads, not where it
/// samples. Q6_K has no routed-expert kernel and is the type that produced the
/// Laguna NaN, so it is the right probe.
#[test]
fn a_type_with_no_arm_is_refused_up_front() {
    let q = MoeExpertQuant { gate_up: GgmlType::Q6_K, down: GgmlType::Q2_K };
    let e = q.pair_kernel(5120).expect_err("Q6_K experts must be refused");
    let msg = format!("{e}");
    assert!(
        msg.contains("Q6_K") && msg.contains("emitter arm"),
        "the refusal should name the type and point at the missing arm, got: {msg}"
    );
}

/// A dimension that is not a whole number of blocks is a stride bug waiting to
/// happen, so it must be refused rather than truncated.
#[test]
fn a_ragged_dimension_is_refused() {
    let q = MoeExpertQuant { gate_up: GgmlType::IQ1_S, down: GgmlType::IQ1_S };
    assert!(
        q.pair_kernel(5121).is_err(),
        "5121 weights is not a whole number of 256-weight blocks"
    );
}
