//! The V4.1 kernels must reach the engine crate, not just the emitter's gates.
//!
//! For the whole of this port the twelve V4.1 kernels were emitted only into
//! `mlir_to_msl_tests`' OUT_DIR. `crates/ds4_metal/build.rs` reads
//! `benchmarks/ds4_msl/emitted/` and `emitted_qwen4/`, neither of which held
//! them, so eight green gates sat on kernels no engine could load. This asserts
//! the baked constant is actually populated, which the gates cannot see.

#![cfg(target_os = "macos")]

#[test]
fn v41_kernels_are_baked_into_the_engine_crate() {
    let src = ds4_metal::v41_source::v41_emitted_source();
    assert!(
        !src.is_empty(),
        "V41_EMITTED_SOURCE is empty: benchmarks/ds4_msl/emitted_v41/v41.metal was missing at \
         build time. Regenerate it with \
         `V41_REGEN=1 cargo test -p mlir_to_msl_tests --test v41_emitted_current`."
    );
    // Anti-vacuity: a non-empty file of comments would pass an is_empty check.
    let entries = src.matches("[[host_name(").count() + src.matches("\nkernel void ").count();
    assert!(entries >= 12, "expected at least twelve entry points in the baked source, found {entries}");
    for k in ["dsv41_engram_add", "dsv41_carry_copy", "dsv41_pool2", "dsv41_candidate_filter"] {
        assert!(src.contains(k), "the baked V4.1 source is missing {k}");
    }
}
