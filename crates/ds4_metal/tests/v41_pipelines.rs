//! Every V4.1 decode kernel must become a usable compute pipeline, from BOTH
//! libraries: the reference's (`V41_BRIDGE_SOURCE`) and ours
//! (`V41_EMITTED_SOURCE`). A runner switches per kernel between them, so a
//! kernel that resolves in one and not the other is a hole in that switch.
//!
//! It also records each pipeline's `maxTotalThreadsPerThreadgroup`. That number
//! is the trap the Qwen3.8 port hit: a pipeline whose maximum is below the width
//! the host dispatches does NOT error, the dispatch simply does not run, and the
//! output is whatever was in the buffer. Out-of-lining one shared helper took a
//! kernel from 1024 to 832 and silently disabled it.
//!
//! The floor asserted here is 256, which covers every width the reference's host
//! sends for these kernels as far as the dispatch document records them (32 for
//! most, 128 for the indexer pack). The exact per-kernel width has to be
//! re-asserted against the real dispatch when our host issues it — this gate
//! proves the pipelines are not NARROW, not that they match a specific width.

#![cfg(target_os = "macos")]

/// Host names in the reference's library.
const THEIRS: &[&str] = &[
    "kernel_dsv41_quantize",
    "kernel_dsv41_bf16_linear",
    "kernel_dsv41_rope",
    "kernel_dsv41_pool2",
    "kernel_dsv41_candidate_blocks",
    "kernel_dsv41_candidate_filter",
    "kernel_dsv41_engram_add",
    "kernel_dsv41_carry_copy",
    // NOT kernel_dsv41_indexer_pack: see hardware_gated_kernel_is_absent_for_the_stated_reason.
];

/// The same kernels in our emitted library. Ours carry the `ds4_` prefix the
/// emitter gives an entry point; the pairing is what a per-kernel switch needs.
const OURS: &[(&str, &str)] = &[
    ("kernel_dsv41_bf16_linear", "ds4_kernel_dsv41_bf16_linear"),
    ("kernel_dsv41_pool2", "ds4_kernel_dsv41_pool2"),
    ("kernel_dsv41_candidate_blocks", "ds4_kernel_dsv41_candidate_blocks"),
    ("kernel_dsv41_candidate_filter", "ds4_kernel_dsv41_candidate_filter"),
    ("kernel_dsv41_engram_add", "ds4_kernel_dsv41_engram_add"),
    ("kernel_dsv41_carry_copy", "ds4_kernel_dsv41_carry_copy"),
    ("kernel_dsv41_indexer_pack", "ds4_kernel_dsv41_indexer_pack"),
];

const FLOOR: u64 = 256;

/// The reference's source AS HIS HOST COMPILES IT, with the drift macros
/// `ds4_gpu_init` sets by default. The raw source is a different library: with
/// `DS4_METAL_HC_STABLE` off, the HC split's sigmoids take the exp form instead
/// of the tanh form, which changes the gate values and their tail saturation.
/// These gates used the raw source and so measured pipelines his engine never
/// builds.
fn his_source() -> String {
    ds4_metal::v41_bridge::bridge_source_as_he_compiles_it()
}

fn pipelines(device: &metal::Device, src: &str, names: &[&str], label: &str) -> Vec<(String, u64)> {
    let lib = device
        .new_library_with_source(src, &metal::CompileOptions::new())
        .unwrap_or_else(|e| panic!("{label} does not compile: {e}"));
    let mut out = Vec::new();
    for name in names {
        let f = lib
            .get_function(name, None)
            .unwrap_or_else(|e| panic!("{label}: {name} resolves to no function: {e}"));
        let pso = device
            .new_compute_pipeline_state_with_function(&f)
            .unwrap_or_else(|e| panic!("{label}: {name} makes no pipeline: {e}"));
        out.push((name.to_string(), pso.max_total_threads_per_threadgroup() as u64));
    }
    out
}

#[test]
fn every_v41_decode_kernel_makes_a_wide_enough_pipeline() {
    let theirs = his_source();
    let ours = ds4_metal::v41_source::v41_emitted_source();
    assert!(!ours.is_empty(), "our emitted V4.1 library is empty; see v41_emitted_is_baked");
    if theirs.is_empty() {
        eprintln!(
            "SKIP the reference half: no upstream tree was baked (set DS4_V41_UPSTREAM_DIR). \
             Only OUR library was checked."
        );
    }
    let Some(device) = metal::Device::system_default() else {
        eprintln!("SKIP every_v41_decode_kernel_makes_a_wide_enough_pipeline: no Metal device.");
        return;
    };

    let mut narrow = Vec::new();
    if !theirs.is_empty() {
        for (name, max) in pipelines(&device, &theirs, THEIRS, "the V4.1 bridge") {
            eprintln!("  reference {name}: max threadgroup {max}");
            if max < FLOOR {
                narrow.push(format!("reference {name} caps at {max}"));
            }
        }
    }
    let our_names: Vec<&str> = OURS.iter().map(|(_, o)| *o).collect();
    for (name, max) in pipelines(&device, ours, &our_names, "our emitted V4.1 library") {
        eprintln!("  ours      {name}: max threadgroup {max}");
        if max < FLOOR {
            narrow.push(format!("ours {name} caps at {max}"));
        }
    }
    assert!(
        narrow.is_empty(),
        "these pipelines are narrower than the {FLOOR}-thread floor, and a dispatch wider than \
         the cap does not error — it does not run: {narrow:?}"
    );
}

/// The per-kernel switch needs BOTH sides for every kernel it can switch. A name
/// present in one library and absent from the other is a kernel that cannot be
/// A/B'd, which is how the Qwen3.8 port bisected a divergence to one kernel.
#[test]
fn our_kernels_pair_with_the_references() {
    let ours = ds4_metal::v41_source::v41_emitted_source();
    let theirs = his_source();
    assert!(!ours.is_empty());
    for (their_name, our_name) in OURS {
        assert!(ours.contains(our_name), "our library lacks {our_name}");
        if !theirs.is_empty() {
            assert!(theirs.contains(their_name), "the reference lacks {their_name}");
        }
    }
    // The two V4.1 kernels we have only as the reference's, recorded rather than
    // left implicit: a runner must take these from the bridge.
    for only_theirs in ["kernel_dsv41_quantize", "kernel_dsv41_rope"] {
        assert!(
            !OURS.iter().any(|(t, _)| *t == only_theirs),
            "{only_theirs} is now ours too; add it to OURS"
        );
    }
}

/// `kernel_dsv41_indexer_pack` cannot be compared against the reference on this
/// machine, and the reason is in his source rather than in our port: the kernel
/// sits inside `#ifdef DS4_METAL_HAS_TENSOR`, the Metal 4 cooperative-tensor
/// block, which his engine disables on pre-M5 devices ("Metal 4 tensor API
/// disabled for pre-M5/pre-A19 devices"). So the text is in the bridge and the
/// function is not in the built library.
///
/// This is asserted rather than left as a comment because the consequence is
/// easy to misread later: OUR indexer_pack has its own numeric gate and passes,
/// but it has NO reference to be bit-compared against here. That is a gap in the
/// validation, not a passing comparison, and it needs M5-class hardware to close.
#[test]
fn hardware_gated_kernel_is_absent_for_the_stated_reason() {
    let theirs = his_source();
    if theirs.is_empty() {
        eprintln!("SKIP hardware_gated_kernel_is_absent_for_the_stated_reason: no upstream baked.");
        return;
    }
    // The text is there...
    assert!(
        theirs.contains("kernel_dsv41_indexer_pack"),
        "the bridge no longer carries the indexer pack at all; this test is stale"
    );
    // ...behind the tensor-API guard.
    let at = theirs.find("kernel_dsv41_indexer_pack").unwrap();
    let before = &theirs[at.saturating_sub(400)..at];
    assert!(
        before.contains("DS4_METAL_HAS_TENSOR"),
        "the indexer pack is no longer guarded by DS4_METAL_HAS_TENSOR; re-check whether it can          now be compared against the reference on this hardware"
    );

    let Some(device) = metal::Device::system_default() else { return };
    let lib = device
        .new_library_with_source(&theirs, &metal::CompileOptions::new())
        .expect("the bridge compiles");
    assert!(
        lib.get_function("kernel_dsv41_indexer_pack", None).is_err(),
        "the reference's indexer pack now BUILDS here, so the tensor API is available:          add it back to THEIRS and bit-compare ours against it"
    );
    eprintln!(
        "indexer_pack: present in the reference's source, absent from the built library          (DS4_METAL_HAS_TENSOR off on this device). Ours has a numeric gate but no          reference comparison here."
    );
}
