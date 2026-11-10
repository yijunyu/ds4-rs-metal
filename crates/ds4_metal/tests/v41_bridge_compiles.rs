//! The reference's V4.1 kernels must compile as ONE Metal library here, because
//! that is what a V4.1 runner will load before any of ours is swapped in. If his
//! set does not build in this harness there is no known-good baseline to gate a
//! new host against, and a first divergence could not be attributed to the host
//! rather than to a kernel.
//!
//! Compile and function resolution only: no dispatch, no command buffers.

#![cfg(target_os = "macos")]

/// Every host name V4.1 single-token decode dispatches, from
/// `docs/ds4_v41_port/ANTIREZ_DECODE_DISPATCH.md`. Grouped by whether the
/// pipeline takes function constants, because those cannot be resolved plain.
const PLAIN: &[&str] = &[
    "kernel_dsv41_quantize",
    "kernel_dsv41_bf16_linear",
    "kernel_dsv41_rope",
    "kernel_dsv41_pool2",
    "kernel_dsv41_candidate_blocks",
    "kernel_dsv41_candidate_filter",
    "kernel_dsv41_engram_add",
    "kernel_dsv41_carry_copy",
    "kernel_swiglu_flat_f32",
    "kernel_add2_f32",
];

/// Specialised on `FC_mul_mv_nsg` (function-constant index 600).
const MUL_MV: &[&str] = &[
    "kernel_mul_mv_q8_0_f32",
    "kernel_dsv4_shared_gate_up_swiglu_q8_0",
];

#[test]
fn antirez_v41_kernels_compile_as_one_library() {
    let src = ds4_metal::v41_source::v41_bridge_source();
    if src.is_empty() {
        eprintln!(
            "SKIP antirez_v41_kernels_compile_as_one_library: no upstream tree was baked \
             (set DS4_V41_UPSTREAM_DIR and rebuild). The bridge was NOT compile-checked."
        );
        return;
    }
    // Anti-vacuity: an empty-ish source would otherwise "compile" and pass.
    let entries = src.matches("[[host_name(").count() + src.matches("\nkernel void ").count();
    assert!(entries > 200, "the baked bridge has only {entries} entry points; wrong files?");
    eprintln!(
        "V4.1 bridge: {} KiB, {entries} entry points, from {}",
        src.len() / 1024,
        ds4_metal::v41_source::v41_bridge_origin()
    );

    let Some(device) = metal::Device::system_default() else {
        eprintln!("SKIP antirez_v41_kernels_compile_as_one_library: no Metal device.");
        return;
    };
    // WITH HIS MACROS. Compiling the raw source builds a library his engine
    // never runs: `DS4_METAL_HC_STABLE` and `DS4_METAL_NORM_RSQRT_DISABLE` are
    // both on by default in `ds4_gpu_init`, and the first of them swaps the HC
    // split's sigmoids for tanh forms that differ in the last digits and
    // saturate to exactly 0 in the tail. See `v41_bridge::bridge_macros`.
    let as_he_compiles_it = ds4_metal::v41_bridge::bridge_source_as_he_compiles_it();
    let lib = device
        .new_library_with_source(&as_he_compiles_it, &metal::CompileOptions::new())
        .unwrap_or_else(|e| panic!("the V4.1 bridge does not compile as one library: {e}"));

    for name in PLAIN {
        lib.get_function(name, None)
            .unwrap_or_else(|e| panic!("{name} resolves to no function in the bridge: {e}"));
    }
    for name in MUL_MV {
        let fc = metal::FunctionConstantValues::new();
        let nsg = 4i16;
        fc.set_constant_value_at_index(
            &nsg as *const i16 as *const _,
            metal::MTLDataType::Short,
            600,
        );
        lib.get_function(name, Some(fc))
            .unwrap_or_else(|e| panic!("{name} resolves to no function in the bridge: {e}"));
    }
}

/// The macro set is part of the bridge's contract, so it is asserted rather than
/// left to whatever `bridge_macros` happens to return.
///
/// His `ds4_gpu_init` reads each flag with `ds4_gpu_env_bool`, which returns -1
/// when the variable is unset; `hc_stable` and `norm_unify` test `!= 0` and so
/// default ON, while `kv_raw_f32`, `rope_exp2_log2` and `math_safe` test `> 0`
/// and default OFF. `DS4_METAL_HAS_TENSOR` is set only where the Metal 4 tensor
/// API is available, which this hardware is not.
#[test]
fn the_bridge_is_compiled_with_his_default_macros() {
    let have: Vec<&str> = ds4_metal::v41_bridge::bridge_macros().iter().map(|(k, _)| *k).collect();
    if std::env::var("DS4_METAL_HC_STABLE").is_err()
        && std::env::var("DS4_METAL_NORM_RSQRT_DISABLE").is_err()
        && std::env::var("DS4_METAL_KV_RAW_F32").is_err()
        && std::env::var("DS4_METAL_ROPE_EXP2_LOG2").is_err()
    {
        assert_eq!(
            have,
            vec!["DS4_METAL_HC_STABLE", "DS4_METAL_NORM_RSQRT_DISABLE"],
            "with no drift flags in the environment his host defines exactly these two"
        );
    } else {
        eprintln!("NOTE: a drift flag is set in the environment; the macro set is {have:?}");
    }
    assert!(
        !have.contains(&"DS4_METAL_HAS_TENSOR"),
        "the bridge must not define DS4_METAL_HAS_TENSOR: his engine enables it only on \
         hardware with the Metal 4 tensor API, and defining it here would compile kernels \
         that cannot run"
    );

    let src = ds4_metal::v41_source::v41_bridge_source();
    if src.is_empty() {
        eprintln!("SKIP the macro effect check: no upstream tree was baked.");
        return;
    }
    // Mutation proof that the macro reaches the code it is here for: the HC
    // split's sigmoid must be the tanh form, and the raw source must still
    // carry the exp form behind the `#else`.
    let as_he = ds4_metal::v41_bridge::bridge_source_as_he_compiles_it();
    assert!(
        as_he.starts_with("#define DS4_METAL_HC_STABLE 1\n"),
        "the macros are not reaching the source"
    );
    assert!(
        src.contains("0.5f * tanh(0.5f * z) + 0.5f") && src.contains("1.0f / (1.0f + exp(-z))"),
        "the HC sigmoid no longer has both forms; re-check which one his default selects"
    );
}
