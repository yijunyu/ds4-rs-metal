//! Can the IQ2_XXS pair kernel be A/B'd against antirez's original?
//!
//! The handoff records that our pair shim "has never been A/B'd against antirez's
//! original on this workload", and `DS4_V41_FLASH.md` explains the attempt failed
//! with `ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 is not in our emitted
//! library`. That is a statement about ONE of the two libraries, so before
//! treating the A/B as unavailable this asks the narrow question: which of the
//! four plausible names resolves, and in which library?
//!
//!   kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32       antirez's raw name
//!   ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32   the shim name (build.rs
//!                                                  rewrites his kernel to it)
//!
//! and each through `pipeline` (the bridge/raw library) and `ours_pipeline`
//! (the emitted one). A name that resolves in BOTH libraries is an A/B; a name
//! that resolves in neither is the "no implementation" case the handoff records
//! for the IQ2_XXS DOWN kernel.
//!
//! Nothing is timed and no model is loaded beyond the bridge, so this runs
//! anywhere the device exists.

#[test]
fn which_pair_kernel_names_resolve_and_where() {
    let Ok(bridge) = ds4_metal::v41_bridge::V41Bridge::open() else {
        eprintln!("SKIP: no Metal device");
        return;
    };

    // The SERVED path uses the `slots6` pair (resident bindings), not `_id_`.
    // Both families are listed because the handoff's note is about `_id_` while
    // the walk calls slots6 -- so the A/B that was said to be unavailable may be
    // unavailable for a kernel the served path does not run.
    let names = [
        "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32",
        "ds4_kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32",
        "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32",
        "ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32",
        "kernel_mul_mv_slots6_q2_K_sum6_f32",
    ];

    println!();
    println!("  {:>46}  {:>10}  {:>10}", "name", "specialised", "emitted lib");
    println!("  {:>46}  {:>10}  {:>10}", "----------------------------------------------", "----------", "----------");
    for n in names {
        // These kernels are specialised on the threadgroup width, so a plain
        // `pipeline()` lookup fails for BOTH libraries with "cannot be used to
        // build a pipeline state" -- which is not a missing kernel. The real
        // question is whether the specialised fetch succeeds.
        // The `ds4_...sum6` entry point declares function constant 600 and no
        // plain pipeline can be built from it -- Metal ABORTS the process rather
        // than returning an error, so it is skipped here and asked through the
        // specialised seam in the `ours` column instead.
        let raw = bridge.specialised_shorts_for_test(n, 600, 2).is_ok();
        // Our slots6 pair now declares function constant 601 (rows per
        // simdgroup), so plain `ours_pipeline` CANNOT fetch it -- reporting that
        // as "no implementation" would be false. Ask the specialised seam with
        // the constant the kernel actually declares.
        // Both slots6 halves now declare function constants (600 for NSG, and
        // 601/602/603 on the pair), so plain `ours_pipeline` cannot fetch either;
        // ask the specialised seam with what each declares.
        let ours = match n {
            "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32" => {
                bridge.ours_specialised_for_test(n, &[(600, 2), (601, 4)]).is_ok()
            }
            // The HOST name, not the `ds4_` name: `ours_pipeline` maps host ->
            // `ds4_` internally, and for a kernel that declares a function
            // constant Metal ABORTS the process rather than returning an error.
            "kernel_mul_mv_slots6_q2_K_sum6_f32" => {
                bridge.ours_specialised_for_test(n, &[(600, 2)]).is_ok()
            }
            _ => bridge.ours_pipeline(n).is_ok(),
        };
        println!(
            "  {n:>46}  {:>10}  {:>10}",
            if raw { "yes" } else { "no" },
            if ours { "yes" } else { "no" }
        );
    }
    println!();
    println!("  A/B is available where BOTH columns say a usable pipeline exists for");
    println!("  the same arithmetic -- the raw name in the bridge lib is his, the shim");
    println!("  name in the emitted lib is ours.");
    println!();
}
