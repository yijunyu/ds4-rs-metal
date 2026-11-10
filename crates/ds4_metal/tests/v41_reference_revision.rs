//! Which reference version did this V4.1 bridge come from?
//!
//! The suite next door compares our host, stage by stage, against antirez's own kernels baked
//! out of his tree. That makes every "bit-identical" result in it a statement about a specific
//! reference VERSION -- and until this file existed, the version was not recorded anywhere.
//! `v41_bridge.rs` said "every number below was read out of `ds4_metal.m` at the pinned
//! commit" and named no commit; the pin was a directory, which answers where the kernels came
//! from and nothing about what they said at the time.
//!
//! WHAT THAT COST, because this is not a tidiness argument. On 2026-10-19 antirez fixed Metal
//! compressed-attention causality (`902baeb`, PR #1135) and compressed-key causality in Metal
//! visual attention (`e5b19e2`). The tree our bridge was baked from predates both. So the
//! V4.1 compressed-attention stages recorded as bit-identical agreed with a reference carrying
//! a bug its author has since fixed -- which is exactly what a GPU-to-GPU parity harness is
//! built to do, and exactly why the reference version has to travel with the result.
//!
//! This file does not assert the reference is current. Pinning to an older tree is a
//! legitimate choice and the bridge says so in its own comments. It asserts only that the
//! version is KNOWN, and reports whether the known-missing fixes are in it.

#![cfg(target_os = "macos")]

use ds4_metal::v41_source;

/// Fixes in antirez's tree that a baked reference may or may not carry, with what each one
/// means for the stages this suite compares. Checked by ancestry when the object is present.
const UPSTREAM_FIXES: &[(&str, &str)] = &[
    ("902baeb", "Metal compressed-attention causality (PR #1135)"),
    ("e5b19e2", "compressed-key causality in Metal visual attention"),
];

#[test]
fn a_baked_reference_records_which_revision_it_is() {
    let origin = v41_source::v41_bridge_origin();
    let rev = v41_source::v41_bridge_rev();
    let dirty = v41_source::v41_bridge_dirty();

    if origin.is_empty() {
        eprintln!("SKIP: no V4.1 upstream was baked, so there is no reference to attribute");
        assert!(
            v41_source::v41_bridge_source().is_empty(),
            "the bridge source is non-empty while its origin is empty, so kernels were baked \
             from somewhere this build cannot name"
        );
        return;
    }

    eprintln!();
    eprintln!("== the reference this V4.1 bridge was baked from ==");
    eprintln!("   origin {origin}");
    eprintln!("   rev    {}", if rev.is_empty() { "UNKNOWN" } else { rev });
    eprintln!("   dirty  {dirty}");

    assert!(
        !rev.is_empty(),
        "the V4.1 bridge was baked from {origin} but its revision was not recorded, so every \
         parity result in this suite is unattributable to a reference version. The build script \
         reads it with `git -C <origin> rev-parse HEAD`; an origin that is not a git checkout \
         cannot be used as a parity reference for exactly this reason."
    );
    if dirty {
        eprintln!(
            "   NOTE: that tree had uncommitted changes, so {rev} is a LOWER BOUND on the \
             kernels baked here rather than a description of them."
        );
    }
}

#[test]
fn report_which_upstream_causality_fixes_the_baked_reference_carries() {
    let origin = v41_source::v41_bridge_origin();
    if origin.is_empty() {
        eprintln!("SKIP: no upstream baked");
        return;
    }
    eprintln!();
    eprintln!("== upstream fixes, against the baked reference ==");
    for (sha, what) in UPSTREAM_FIXES {
        // VERIFY THE OBJECT EXISTS BEFORE TRUSTING THE ANCESTRY TEST. `git merge-base
        // --is-ancestor` exits non-zero both for "not an ancestor" and for "no such commit",
        // so reading its status alone reports a fix as ABSENT when it was merely never
        // fetched into this clone. That false negative is one `||` away and it is the whole
        // reason this loop is written in two steps.
        let present = std::process::Command::new("git")
            .args(["-C", origin, "cat-file", "-t", sha])
            .output()
            .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "commit")
            .unwrap_or(false);
        if !present {
            eprintln!("   {sha}  CANNOT CHECK — object not in this clone — {what}");
            eprintln!("            (fetch upstream into {origin} to make this checkable)");
            continue;
        }
        let is_ancestor = std::process::Command::new("git")
            .args(["-C", origin, "merge-base", "--is-ancestor", sha, "HEAD"])
            .status()
            .map(|st| st.success())
            .unwrap_or(false);
        if is_ancestor {
            eprintln!("   {sha}  present  — {what}");
        } else {
            eprintln!("   {sha}  ABSENT   — {what}");
            eprintln!(
                "            any stage this touches was compared against pre-fix behaviour, \
                 so its agreement is agreement with the bug"
            );
        }
    }
    eprintln!();
    eprintln!("   Reported, NOT gated: pinning to an older reference is a deliberate choice.");
    eprintln!("   What is gated is that the revision is recorded at all (the test above).");
}
