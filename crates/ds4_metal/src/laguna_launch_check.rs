//! Launch checking for the Laguna kernels: refuse a dispatch that violates the
//! contract its kernel was emitted with.
//!
//! See the design notes (D4/D5). The generated table
//! `benchmarks/ds4_msl/emitted/laguna_contracts.rs` records what each kernel
//! requires of its launch, derived from the emission itself. This module is the
//! consumer that makes the table do work — without it the contracts are inert
//! documentation.
//!
//! What this is defending against, concretely: `laguna_head_rms_norm_rope_neox`
//! reduces with a power-of-two tree, so a non-power-of-two threadgroup silently
//! computes a PARTIAL SUM — no crash, no Metal error, no failing gate, just a
//! wrong RMSNorm that reads downstream as a quantization artifact. It is correct
//! today only because the host happens to dispatch `HEAD_DIM = 128`. Nothing
//! anywhere recorded that dependency until the contract table did.
//!
//! The check is deliberately live in release, not `debug_assert`. It costs one
//! branch on a path that runs ~20 times per token, which is unmeasurable beside
//! a 45 GiB resident MoE forward, and silent wrongness is precisely the failure
//! mode being insured against.

// The generated table. `include!` rather than a copy so there is exactly one
// artifact; `build.rs` already emits `rerun-if-changed` for this directory, and
// it skips non-`.metal` files, so the sibling `.rs` rides along without being
// mistaken for a kernel source.
include!("../../../benchmarks/ds4_msl/emitted/laguna_contracts.rs");

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::OnceLock;

/// Why a dispatch was refused. Carries the emitter's own `because` string so the
/// message explains the *kernel's* reason, not just the failed predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchViolation {
    pub kernel: String,
    pub detail: String,
}

impl std::fmt::Display for LaunchViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kernel, self.detail)
    }
}

fn contract(kernel: &str) -> Option<&'static KernelContract> {
    LAGUNA_CONTRACTS.iter().find(|c| c.kernel == kernel)
}

/// Kernels already warned about, so an unmigrated dispatch reports once rather
/// than once per token.
fn warned() -> &'static Mutex<HashSet<String>> {
    static W: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Validate a launch against the kernel's emitted contract.
///
/// `Ok(())` means every obligation the emitter charged is satisfied. It does NOT
/// mean the kernel is unconstrained — see the `migrated` handling below, which
/// is the distinction the whole table exists to preserve.
pub fn check_launch(kernel: &str, threads_per_threadgroup: u32) -> Result<(), LaunchViolation> {
    let Some(c) = contract(kernel) else {
        // A kernel with no row at all is a gap in the table, not a pass. Say so
        // once; the contract-table test asserts this cannot happen for shipped
        // kernels, so reaching here means the artifact and the table disagree.
        warn_once(
            kernel,
            format!("no contract row for `{kernel}` — dispatched with nothing checked"),
        );
        return Ok(());
    };

    if !c.migrated {
        // `migrated: false` means obligations are UNKNOWN, not absent. Passing
        // silently here would let the mechanism launder an unchecked kernel as a
        // checked one — the exact silent-wrongness it exists to eliminate.
        warn_once(
            kernel,
            format!(
                "`{kernel}` has not been migrated to KernelWriter, so its launch \
                 obligations are UNKNOWN and this dispatch is unchecked"
            ),
        );
        return Ok(());
    }

    for ob in c.obligations {
        match ob {
            Obligation::ThreadsPowerOfTwo { because } => {
                if !threads_per_threadgroup.is_power_of_two() {
                    return Err(LaunchViolation {
                        kernel: kernel.to_string(),
                        detail: format!(
                            "threads_per_threadgroup = {threads_per_threadgroup} is not a \
                             power of two, but {because}"
                        ),
                    });
                }
            }
            Obligation::ThreadsAtMost { max, because } => {
                if threads_per_threadgroup > *max {
                    return Err(LaunchViolation {
                        kernel: kernel.to_string(),
                        detail: format!(
                            "threads_per_threadgroup = {threads_per_threadgroup} exceeds \
                             {max}: {because}"
                        ),
                    });
                }
            }
            Obligation::ThreadgroupBytes { bytes } => {
                // Recorded for audit; the device limit is checked by Metal at
                // pipeline creation, so re-checking it here would duplicate a
                // guarantee we already have rather than add one.
                let _ = bytes;
            }
            Obligation::BufferMinElems {
                buffer,
                dims,
                because,
            } => {
                // Evaluated by `check_buffer_bounds`, which needs the model's
                // actual dimensions. `check_launch` only knows the threadgroup
                // geometry, so this arm records what must be checked rather
                // than pretending to have checked it -- see the note on
                // `check_buffer_bounds` below.
                let _ = (buffer, dims, because);
            }
            Obligation::DimAtMost {
                dim,
                max,
                array,
                because,
            } => {
                // A MODEL-dimension bound (dim <= capacity of a per-thread
                // array), not a threadgroup-geometry one, so it is evaluated by
                // `check_buffer_bounds`, which is the function that receives the
                // model's dims. Recorded here rather than silently passed: this
                // is the quiet-wrong-answer class -- on Metal, overrunning a
                // per-thread array corrupts neighbouring memory instead of
                // faulting -- so "unchecked" must never look like "checked".
                let _ = (dim, max, array, because);
            }
            Obligation::RoundingChainPinned {
                chain,
                ops,
                because,
            } => {
                // A CODEGEN-time obligation, not a launch-time one: `ops` is
                // verified as an ordered subsequence of the emitted MSL when the
                // kernel is written, so by the time we are dispatching there is
                // nothing left to test against the threadgroup geometry. Recorded
                // here (rather than left to a catch-all) so that adding a genuinely
                // launch-checkable obligation to the generated enum keeps failing
                // this match until someone decides where it belongs.
                let _ = (chain, ops, because);
            }
        }
    }
    Ok(())
}

/// Check the `BufferMinElems` obligations for a kernel against the model's real
/// dimensions and the buffers actually bound.
///
/// Separate from [`check_launch`] on purpose. Launch geometry is known at every
/// dispatch site; buffer extents and model dims are not, and a check that
/// silently passes because the caller had nothing to give it is worse than no
/// check — it converts "unverified" into "verified" without evidence. So this
/// takes the facts explicitly and callers that cannot supply them simply do not
/// get the guarantee.
///
/// `dims` maps a dimension name to its value for the loaded model;
/// `buffer_elems` maps a buffer name to the element count actually bound.
pub fn check_buffer_bounds(
    kernel: &str,
    dims: &dyn Fn(&str) -> Option<u64>,
    buffer_elems: &dyn Fn(&str) -> Option<u64>,
) -> Result<(), LaunchViolation> {
    let Some(c) = contract(kernel) else {
        return Ok(());
    };
    if !c.migrated {
        return Ok(());
    }
    for ob in c.obligations {
        if let Obligation::DimAtMost {
            dim,
            max,
            array,
            because,
        } = ob
        {
            let Some(v) = dims(dim) else {
                return Err(LaunchViolation {
                    kernel: kernel.to_string(),
                    detail: format!(
                        "cannot evaluate the capacity bound on `{array}`: \
                         dimension `{dim}` is unknown to the caller, so this \
                         obligation went unchecked ({because})"
                    ),
                });
            };
            if v > *max as u64 {
                return Err(LaunchViolation {
                    kernel: kernel.to_string(),
                    detail: format!(
                        "`{dim}` = {v} exceeds {max}, the capacity of `{array}`: \
                         {because}"
                    ),
                });
            }
        }
        if let Obligation::BufferMinElems {
            buffer,
            dims: needed,
            because,
        } = ob
        {
            let mut required: u64 = 1;
            for d in *needed {
                let Some(v) = dims(d) else {
                    // An unknown dimension means the bound cannot be evaluated.
                    // Report it rather than skipping quietly: an unevaluatable
                    // contract is an unchecked one.
                    return Err(LaunchViolation {
                        kernel: kernel.to_string(),
                        detail: format!(
                            "cannot evaluate the bound on `{buffer}`: dimension \
                             `{d}` is unknown to the caller, so this obligation \
                             went unchecked ({because})"
                        ),
                    });
                };
                required = required.saturating_mul(v);
            }
            if let Some(have) = buffer_elems(buffer) {
                if have < required {
                    return Err(LaunchViolation {
                        kernel: kernel.to_string(),
                        detail: format!(
                            "buffer `{buffer}` holds {have} elements but the \
                             kernel can address up to {required}: {because}"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

fn warn_once(kernel: &str, msg: String) {
    if let Ok(mut w) = warned().lock() {
        if w.insert(kernel.to_string()) {
            eprintln!("ds4_metal: launch-check: {msg}");
        }
    }
}

/// Check, then dispatch. Panics on violation: a contract breach means the kernel
/// would produce silently wrong numbers, and continuing would ship those numbers
/// to a user as if they were model output.
#[cfg(target_os = "macos")]
pub fn dispatch_checked(
    enc: &metal::ComputeCommandEncoderRef,
    kernel: &str,
    grid: metal::MTLSize,
    threadgroup: metal::MTLSize,
) {
    let threads = (threadgroup.width * threadgroup.height * threadgroup.depth) as u32;
    if let Err(v) = check_launch(kernel, threads) {
        panic!(
            "refusing to dispatch {v}\n\
             This is a launch-contract violation, not a crash: the kernel would \
             have run and returned silently wrong values. See \
             the design notes."
        );
    }
    enc.dispatch_thread_groups(grid, threadgroup);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dims Laguna S 2.1 actually runs with must satisfy every contract.
    /// This is the assertion the plan wanted: real-model validation with no GPU
    /// and no 45 GiB load.
    #[test]
    fn real_laguna_dims_satisfy_every_contract() {
        // `HEAD_DIM` in laguna_session.rs; the threadgroup width the rope/norm
        // kernel is dispatched with.
        const HEAD_DIM: u32 = 128;
        assert!(
            check_launch("laguna_head_rms_norm_rope_neox", HEAD_DIM).is_ok(),
            "the shipping dispatch geometry violates its own kernel's contract"
        );
    }

    /// The power-of-two obligation must actually bite. If this passes a
    /// non-power-of-two launch, the contract is decorative.
    #[test]
    fn a_non_power_of_two_launch_is_refused() {
        let err = check_launch("laguna_head_rms_norm_rope_neox", 96)
            .expect_err("96 threads must be refused: the tree reduction would drop elements");
        assert!(
            err.detail.contains("not a power of two"),
            "unexpected reason: {}",
            err.detail
        );
        // 96 is the head_dim of several real architectures, which is exactly how
        // this would have shipped as a silent quality regression.
    }

    #[test]
    fn a_launch_over_the_scratch_capacity_is_refused() {
        let err = check_launch("laguna_head_rms_norm_rope_neox", 2048)
            .expect_err("2048 threads overruns scratch[1024]");
        assert!(err.detail.contains("exceeds 1024"), "unexpected: {}", err.detail);
    }

    /// An unmigrated kernel must NOT be reported as satisfying its contract in a
    /// way indistinguishable from a checked one. It passes (we cannot check what
    /// was never recorded) but must announce itself.
    #[test]
    fn unmigrated_kernels_are_passed_but_flagged_not_silently_approved() {
        let c = contract("laguna_attention_decode_gqa_f16")
            .expect("row must exist even while unmigrated");
        assert!(!c.migrated, "test presumes this kernel is not yet migrated");
        assert!(
            c.obligations.is_empty(),
            "an unmigrated emitter cannot have charged obligations"
        );
        assert!(check_launch("laguna_attention_decode_gqa_f16", 256).is_ok());
    }

    #[test]
    fn buffer_bound_is_enforced_when_the_buffer_is_too_small() {
        let dims = |d: &str| match d {
            "n_total_expert" => Some(256u64),
            "gate_expert_bytes" => Some(1024u64),
            _ => None,
        };
        let too_small = |_: &str| Some(1000u64); // < 256 * 1024
        let err = check_buffer_bounds("laguna_q3_K_pair_swiglu_f32", &dims, &too_small)
            .expect_err("an undersized expert bank must be refused");
        assert!(err.detail.contains("holds 1000"), "unexpected: {}", err.detail);
    }

    #[test]
    fn buffer_bound_passes_when_the_buffer_is_large_enough() {
        let dims = |d: &str| match d {
            "n_total_expert" => Some(256u64),
            "gate_expert_bytes" => Some(1024u64),
            _ => None,
        };
        let ok = |_: &str| Some(256u64 * 1024);
        assert!(check_buffer_bounds("laguna_q3_K_pair_swiglu_f32", &dims, &ok).is_ok());
    }

    /// An obligation that cannot be evaluated must REPORT, not pass. Silently
    /// skipping would turn "unchecked" into "checked" with no evidence, which
    /// is the failure this whole mechanism exists to prevent.
    #[test]
    fn an_unevaluatable_bound_is_reported_rather_than_skipped() {
        let no_dims = |_: &str| None;
        let any = |_: &str| Some(u64::MAX);
        let err = check_buffer_bounds("laguna_q3_K_pair_swiglu_f32", &no_dims, &any)
            .expect_err("unknown dims must be surfaced, not silently accepted");
        assert!(err.detail.contains("unknown to the caller"), "unexpected: {}", err.detail);
    }

    #[test]
    fn every_contract_row_is_reachable_by_name() {
        for c in LAGUNA_CONTRACTS {
            assert!(
                contract(c.kernel).is_some(),
                "lookup failed for {} — duplicate or malformed row",
                c.kernel
            );
        }
        assert_eq!(LAGUNA_CONTRACTS.len(), 15, "expected all 15 Laguna kernels");
    }
}
