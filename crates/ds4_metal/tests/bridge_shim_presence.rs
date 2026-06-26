//! ds4flash REGRESSION 1 guard — bridge-shim presence in the baked MSL.
//!
//! Regression (fixed in 6bb236dc3): `build.rs` resolved the `bridge_shims`
//! dir relative to `DS4_UPSTREAM_DIR`. When the app FFI build points
//! `DS4_UPSTREAM_DIR` OUTSIDE the repo (it sets it to `~/work/ds4`), the shim
//! path became a bogus `$HOME/bridge_shims`, so all 26 fused DeepSeek-V4
//! shim kernels were silently dropped from `ANTIREZ_BRIDGE_SOURCE`. Every
//! `get_function` for those pipelines then failed at runtime, e.g.
//! `get_function(ds4_dsv4_hc_collapse_rms_mv_f32) failed`, and ds4flash prefill
//! died. The fix (`bridge_shims_dir()`) resolves the shims from
//! `CARGO_MANIFEST_DIR` so they are baked regardless of `DS4_UPSTREAM_DIR`.
//!
//! This test is the always-on CI guard: it re-derives the set of shim kernel
//! symbols directly from `benchmarks/ds4_msl/bridge_shims/*.metal` (the source
//! of truth) and asserts every one of them appears in the `ANTIREZ_BRIDGE_SOURCE`
//! that `build.rs` baked into `$OUT_DIR/kernel_sources.rs`. No GPU, no model,
//! no Metal runtime — pure string inspection of the build artifact.
//!
//! Run:  cargo test -p ds4_metal --test bridge_shim_presence
//!
//! To reproduce the EXACT regression environment (shims resolved while
//! `DS4_UPSTREAM_DIR` points outside the repo) see `scripts/ds4flash_shim_gate.sh`.

// Pull in the build-script artifact. Cargo sets OUT_DIR for integration-test
// compilation to this package's build-script output dir, so `ANTIREZ_BRIDGE_SOURCE`
// (and `KERNEL_SOURCES`) become module-local consts here — no dependency on the
// (macOS-only) crate internals, so this compiles and runs on Linux CI too.
include!(concat!(env!("OUT_DIR"), "/kernel_sources.rs"));

use std::fs;
use std::path::PathBuf;

/// Repo path to the checked-in bridge shims.
fn bridge_shims_dir() -> PathBuf {
    // crates/ds4_metal -> crates -> <repo root>
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest
        .parent()
        .and_then(|p| p.parent())
        .expect("CARGO_MANIFEST_DIR has two parents")
        .to_path_buf();
    repo.join("benchmarks/ds4_msl/bridge_shims")
}

/// Collect every `kernel void <symbol>(` name defined across the shim files.
fn collect_shim_symbols(dir: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read bridge_shims dir {}: {e}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("metal") {
            continue;
        }
        let body = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read shim {}: {e}", path.display()));
        let needle = "kernel void ";
        for (idx, _) in body.match_indices(needle) {
            let after = &body[idx + needle.len()..];
            let end = match after.find('(') {
                Some(e) => e,
                None => continue,
            };
            let name = after[..end].trim();
            if !name.is_empty() && !name.contains(char::is_whitespace) {
                out.push(name.to_string());
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

#[test]
fn all_bridge_shim_kernels_are_baked_into_antirez_bridge_source() {
    let dir = bridge_shims_dir();
    assert!(
        dir.is_dir(),
        "bridge_shims dir missing at {} — the checked-in fused DeepSeek-V4 \
         shims are the source of truth for this test",
        dir.display()
    );

    // There must be a shim file for every one of the 26 fused kernels.
    let n_files = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("metal"))
        .count();
    assert!(
        n_files >= 26,
        "expected >= 26 bridge-shim .metal files, found {n_files} in {}",
        dir.display()
    );

    let symbols = collect_shim_symbols(&dir);
    assert!(
        !symbols.is_empty(),
        "no `kernel void <symbol>` definitions found under {} — shim parsing broke",
        dir.display()
    );

    // The core assertion: every shim symbol must be present in the baked bridge.
    // Under Regression 1 these were ALL missing when DS4_UPSTREAM_DIR pointed
    // outside the repo.
    let mut missing = Vec::new();
    for sym in &symbols {
        if !ANTIREZ_BRIDGE_SOURCE.contains(sym.as_str()) {
            missing.push(sym.clone());
        }
    }
    assert!(
        missing.is_empty(),
        "REGRESSION 1: {} bridge-shim kernel(s) MISSING from baked \
         ANTIREZ_BRIDGE_SOURCE (build.rs dropped the shims): {:?}\n\
         This is exactly the silent-drop that broke ds4flash prefill. \
         Check bridge_shims_dir() resolution in crates/ds4_metal/build.rs.",
        missing.len(),
        missing
    );
}

/// Belt-and-suspenders: the specific decode-critical kernels named in the
/// original incident must be present by exact name. If someone renames a shim
/// file or symbol, the dynamic check above still guards the file set; this
/// check pins the four named-in-the-bug symbols so the regression can never
/// silently come back under a rename.
#[test]
fn decode_critical_named_shims_present() {
    const REQUIRED: &[&str] = &[
        "ds4_dsv4_hc_collapse_rms_mv_f32",
        "ds4_dsv4_hc_collapse_rms_mv_f16",
        "ds4_kernel_silu_f32_4",
        "ds4_kernel_dsv4_rope_tail_f32",
        "ds4_kernel_dsv4_softplus_sqrt_f32_4",
    ];
    let mut missing = Vec::new();
    for sym in REQUIRED {
        if !ANTIREZ_BRIDGE_SOURCE.contains(sym) {
            missing.push(*sym);
        }
    }
    assert!(
        missing.is_empty(),
        "REGRESSION 1: decode-critical DeepSeek-V4 shim(s) missing from \
         ANTIREZ_BRIDGE_SOURCE: {missing:?}"
    );
}

/// Sanity: the bridge must be more than just the preamble. A preamble-only
/// bridge (upstream metal dir not found) still passes the shim checks above —
/// the shims append even with no upstream — but a healthy build should also
/// carry the antirez raw kernels. This is a soft guard: it only fires if the
/// bridge is suspiciously tiny (preamble is ~700 bytes).
#[test]
fn antirez_bridge_source_is_non_trivial() {
    assert!(
        ANTIREZ_BRIDGE_SOURCE.len() > 2_000,
        "ANTIREZ_BRIDGE_SOURCE is only {} bytes — looks preamble-only; \
         the shims may be present but the antirez upstream metal sources were \
         not found at build time (check DS4_UPSTREAM_DIR / workspace upstream).",
        ANTIREZ_BRIDGE_SOURCE.len()
    );
}
