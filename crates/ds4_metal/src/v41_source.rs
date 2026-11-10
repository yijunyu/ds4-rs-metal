//! Build-generated V4.1 Metal source constants.
//!
//! `build.rs` bakes antirez's own V4.1 kernels (the vendored
//! `benchmarks/ds4_msl/upstream_v41` tree) and tile-rs's emitted replacements
//! into `OUT_DIR/v41_source.rs`. The bridge compiles the reference library
//! first, so any divergence is unambiguously a host bug, then swaps in ours one
//! kernel at a time.
#![cfg(target_os = "macos")]

include!(concat!(env!("OUT_DIR"), "/v41_source.rs"));

/// antirez's own V4.1 kernels, baked from the pinned upstream tree.
pub fn v41_bridge_source() -> &'static str {
    V41_BRIDGE_SOURCE
}

/// tile-rs's emitted V4.1 decode kernels.
pub fn v41_emitted_source() -> &'static str {
    V41_EMITTED_SOURCE
}

/// The upstream directory the V4.1 bridge was baked from (empty when absent).
pub fn v41_bridge_origin() -> &'static str {
    V41_BRIDGE_ORIGIN
}

/// That tree's git HEAD at bake time; empty when unknown.
pub fn v41_bridge_rev() -> &'static str {
    V41_BRIDGE_REV
}

/// Whether the baked tree had modified tracked files.
pub fn v41_bridge_dirty() -> bool {
    V41_BRIDGE_DIRTY
}
