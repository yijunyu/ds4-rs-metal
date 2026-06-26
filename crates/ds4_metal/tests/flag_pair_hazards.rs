//! Flag/feature PAIR hazard guards for the chunk-prefill fast stack.
//!
//! SHAPE (the bug class this file exists to catch): **two features that are each
//! individually CORRECT race when COMBINED.** The precedent is 6489bb2da — the
//! bounded event-pipeline (`DS4_CHUNK_COMMIT_EVENT`) and 2-layer commit packing
//! (`commit_every=2`) were both fine alone; together they raced the compressor
//! ring and produced degenerate output at L=3000 (best-of-N real-text needle
//! recall: EVENT×ce2 = 2/2 degenerate). The fix made the pair MUTUALLY EXCLUSIVE.
//! The follow-ups (728958ed6 mac-app port, 7075b7e6e cb-command-count budget)
//! extend the same idea.
//!
//! These tests are CPU-ONLY: they exercise the flag-RESOLUTION logic and inspect
//! the engine source as text (the `bridge_shim_presence.rs` precedent). No Metal,
//! no GPU, no model, no command buffer. Nothing here may start a GPU context —
//! a second Metal context can wedge the GPU (recovery = reboot).
//!
//! Run:  cargo test -p ds4_metal --test flag_pair_hazards
//!       cargo test -p ds4_metal --test flag_pair_hazards -- --ignored   # unfixed hazards
//!
//! Tests encoding a NOT-YET-FIXED hazard are `#[ignore]`d and named `hazard_*`.
//! They are executable specifications of the intended fix: when the fix lands,
//! drop the `#[ignore]` and they become permanent regression guards.
//!
//! ── Why a reference resolver ──────────────────────────────────────────────
//! The shipping flag resolution is inlined in `DecodeSession::prefill`
//! (decode_runner.rs ~1723-1834) and reads/writes PROCESS-WIDE env vars, so it
//! cannot be called without a GPU session. `ChunkFlags::resolve` below is a pure
//! restatement of the INTENDED invariants. The `src_*` tests then assert the
//! shipping source actually implements them, so the reference can't silently
//! drift from the engine.

use std::path::PathBuf;

// ───────────────────────── source access (no GPU) ─────────────────────────

fn crate_src(file: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join(file);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// The body of `pub fn <name>` in `src`, cut at the START of the next item so a
/// scan can never bleed into a sibling function and pass spuriously (e.g.
/// `commit_pipelined`'s window reaching `event_split`'s `note_cb_committed`).
fn fn_body<'a>(src: &'a str, name: &str) -> &'a str {
    let sig = format!("pub fn {name}");
    let at = src
        .find(&sig)
        .unwrap_or_else(|| panic!("`{sig}` not found in deferred.rs — renamed? update this test"));
    let rest = &src[at + sig.len()..];
    // Next item starts at the next 4-space-indented `pub fn` / `fn` / doc comment.
    let end = ["\n    pub fn ", "\n    fn ", "\n    /// "]
        .iter()
        .filter_map(|m| rest.find(m))
        .min()
        .unwrap_or(rest.len());
    &rest[..end]
}

/// The `DecodeSession::prefill` fast-stack region: the auto-`set_var` stack plus
/// the commit_every / event-pipeline exclusion block.
fn prefill_flag_region() -> String {
    let s = crate_src("decode_runner.rs");
    let start = s
        .find("DS4_CHUNK_BATCHED_IDX\", \"DS4_CHUNK_ATTN_NOSYNC")
        .expect("fast-stack set_var list not found in decode_runner.rs — has it moved/renamed?");
    let end = s[start..]
        .find("let chunk_size =")
        .expect("end of the chunk flag-resolution region not found");
    s[start..start + end].to_string()
}

// ───────────────────────── reference resolver ─────────────────────────

/// The knobs that select GPU scheduling / cb batching / buffer reuse for chunk prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChunkFlags {
    /// `DS4_CHUNK_COMMIT_EVERY` — layers packed per command buffer.
    commit_every: usize,
    /// Any event-pipelined cb split. NOTE: three independent env vars reach this —
    /// `DS4_CHUNK_COMMIT_EVENT=1`, `DS4_CHUNK_EVENT_ONLY=<rel>`, `DS4_CHUNK_EVENT_FIRST=<n>`
    /// (single_buffer_encoder.rs `event_here`).
    event_pipeline: bool,
    /// `DS4_CHUNK_POOL_SCRATCH` — cross-layer reused scratch buffers. Auto-set by the
    /// fast stack. Its contract assumes SEQUENTIAL layers.
    pool_scratch: bool,
    /// `DS4_CHUNK_PIPELINE` — `commit_pipelined` (cb in flight while the CPU encodes on).
    pipeline: bool,
    /// `DS4_CHUNK_POOL_PINGPONG` — the pool's cross-cb WAR mitigation.
    pool_pingpong: bool,
    /// `DS4_CHUNK_COMMIT_ASYNC` — `commit_keep_open`, N cbs in flight, NO event ordering.
    commit_async: bool,
}

impl Default for ChunkFlags {
    fn default() -> Self {
        Self {
            commit_every: 1,
            event_pipeline: false,
            pool_scratch: false,
            pipeline: false,
            pool_pingpong: false,
            commit_async: false,
        }
    }
}

/// A rejected configuration, with the reason surfaced to the user.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rejection(String);

impl ChunkFlags {
    /// The INTENDED resolution: reject known-unsafe pairs LOUDLY rather than
    /// silently picking a winner (the 6489bb2da precedent — "mutually exclusive
    /// AND loud"). `user_set_commit_every` mirrors the shipping code's
    /// `env::var(..).is_err()` check: an EXPLICIT value must not be silently
    /// overridden, it must be rejected.
    fn resolve(self, user_set_commit_every: bool) -> Result<Self, Rejection> {
        // PAIR 1 (6489bb2da): event-pipeline × commit_every=2 races the compressor
        // ring → degenerate real text at L=3000 (2/2 best-of-N).
        if self.event_pipeline && self.commit_every != 1 {
            if user_set_commit_every {
                return Err(Rejection(
                    "DS4_CHUNK_COMMIT_EVENT=1 with an explicit DS4_CHUNK_COMMIT_EVERY=2: \
                     the pair races the compressor ring (degenerate output at L=3000). \
                     Unset one."
                        .into(),
                ));
            }
            // Not user-set → the engine may force it down, but must say so.
            return Ok(Self {
                commit_every: 1,
                ..self
            });
        }
        // PAIR 2: pooled scratch × pipelined commit. The pool reuses ONE buffer per
        // (key,n) across layers and its contract assumes SEQUENTIAL layers;
        // commit_pipelined leaves cb[N] in flight while cb[N+1] is encoded against
        // the SAME pooled buffer → cross-cb WAR. PINGPONG is the only mitigation.
        if self.pool_scratch && self.pipeline && !self.pool_pingpong {
            return Err(Rejection(
                "DS4_CHUNK_POOL_SCRATCH=1 with DS4_CHUNK_PIPELINE=1 and no \
                 DS4_CHUNK_POOL_PINGPONG=1: the reused pooled buffer is read by the \
                 in-flight cb while the next cb overwrites it (WAR corruption)."
                    .into(),
            ));
        }
        // PAIR 3: pooled scratch × async cb chaining. Strictly worse than PAIR 2 —
        // commit_keep_open imposes NO GPU ordering between cbs at all, and there is
        // no ping-pong on that path.
        if self.pool_scratch && self.commit_async {
            return Err(Rejection(
                "DS4_CHUNK_POOL_SCRATCH=1 with DS4_CHUNK_COMMIT_ASYNC=1: async cb \
                 chaining imposes no inter-cb ordering, so concurrent cbs alias the \
                 pooled scratch (WAR corruption)."
                    .into(),
            ));
        }
        Ok(self)
    }
}

// ───────────────────────── PAIR 1: event-pipeline × commit_every ─────────────────────────

/// Each lever ALONE is accepted — the hazard is the PAIR, and over-rejecting
/// would cost the validated default (ce=2 packing) or the opt-in lever.
#[test]
fn pair1_each_lever_alone_is_accepted() {
    let ce2 = ChunkFlags {
        commit_every: 2,
        ..Default::default()
    };
    assert_eq!(
        ce2.resolve(false)
            .expect("ce=2 alone is the validated default"),
        ce2
    );

    let ev = ChunkFlags {
        event_pipeline: true,
        ..Default::default()
    };
    assert_eq!(
        ev.resolve(false)
            .expect("event-pipeline alone is opt-in-able"),
        ev
    );
}

/// The 6489bb2da fix: opting into the event-pipeline without pinning commit_every
/// must force ce=1, never leave the racy pair standing.
#[test]
fn pair1_event_pipeline_forces_commit_every_1() {
    let f = ChunkFlags {
        commit_every: 2,
        event_pipeline: true,
        ..Default::default()
    };
    let r = f
        .resolve(false)
        .expect("engine may force ce=1 when the user did not pin it");
    assert_eq!(
        r.commit_every, 1,
        "event-pipeline must force commit_every=1"
    );
    assert!(r.event_pipeline);
}

/// HAZARD (unfixed) — decode_runner.rs:1801/1809 gate the exclusion on
/// `env::var("DS4_CHUNK_COMMIT_EVERY").is_err()`. If the user EXPLICITLY sets
/// `DS4_CHUNK_COMMIT_EVERY=2` *and* `DS4_CHUNK_COMMIT_EVENT=1`, neither `set_var`
/// fires and BOTH survive → the exact 2/2-degenerate pair, silently.
/// This also covers the PROCESS-WIDE LEAK route: a prior short request's
/// `set_var("DS4_CHUNK_COMMIT_EVERY","2")` makes `is_err()` false for every later
/// request in the process, so a later COMMIT_EVENT=1 request re-forms the pair.
#[test]
#[ignore = "unfixed: exclusion is gated on is_err(), so an explicit/leaked ce=2 defeats it"]
fn hazard_pair1_explicit_commit_every_2_plus_event_must_be_rejected() {
    let f = ChunkFlags {
        commit_every: 2,
        event_pipeline: true,
        ..Default::default()
    };
    let err = f
        .resolve(true)
        .expect_err("explicit ce=2 + event-pipeline must be REJECTED, not silently resolved");
    assert!(
        err.0.contains("DS4_CHUNK_COMMIT_EVENT"),
        "rejection must name the flags: {}",
        err.0
    );
}

/// HAZARD (unfixed) — the exclusion in decode_runner.rs only ever reads
/// `DS4_CHUNK_COMMIT_EVENT`, but single_buffer_encoder.rs `event_here`
/// (~4491-4499) ALSO event-splits on `DS4_CHUNK_EVENT_ONLY` / `DS4_CHUNK_EVENT_FIRST`.
/// Those two reach the identical racy split with the auto-set ce=2 still in place.
#[test]
#[ignore = "unfixed: EVENT_ONLY / EVENT_FIRST bypass the COMMIT_EVENT-only exclusion"]
fn hazard_pair1_all_event_triggers_are_covered_by_the_exclusion() {
    let region = prefill_flag_region();
    for trigger in ["DS4_CHUNK_EVENT_ONLY", "DS4_CHUNK_EVENT_FIRST"] {
        assert!(
            region.contains(trigger),
            "decode_runner's event×commit_every exclusion does not consider {trigger}, but \
             single_buffer_encoder's `event_here` event-splits on it — the pair re-forms."
        );
    }
}

/// The shipping source must keep an explicit exclusion tying the two together.
/// Guards against a future edit quietly deleting the 6489bb2da fix.
#[test]
fn src_event_pipeline_exclusion_is_present() {
    let region = prefill_flag_region();
    assert!(
        region.contains("DS4_CHUNK_COMMIT_EVENT"),
        "the event-pipeline × commit_every exclusion (6489bb2da) is gone from decode_runner.rs"
    );
    assert!(
        region.contains("MUTUALLY") || region.contains("mutually exclusive"),
        "the exclusion's intent comment is gone — re-state it or the pair will be re-defaulted"
    );
}

/// The event-pipeline must NEVER be auto-enabled. 728958ed6 demoted it to opt-in
/// because even ALONE it faulted 1/4 on real-text needle recall.
#[test]
fn src_event_pipeline_is_never_auto_enabled() {
    let region = prefill_flag_region();
    assert!(
        !region.contains("set_var(\"DS4_CHUNK_COMMIT_EVENT\""),
        "DS4_CHUNK_COMMIT_EVENT is auto-enabled again — it is RACY even alone (1/4 faults, \
         728958ed6) and must stay opt-in"
    );
}

// ───────────────────────── PAIR 2/3: pooled scratch × in-flight cbs ─────────────────────────

/// POOL_SCRATCH alone (the shipping default) is fine: every commit on the default
/// path drains, so layers stay sequential — the pool's stated contract.
#[test]
fn pair2_pool_scratch_alone_is_accepted() {
    let f = ChunkFlags {
        pool_scratch: true,
        ..Default::default()
    };
    assert_eq!(
        f.resolve(false)
            .expect("pool alone is the validated default"),
        f
    );
}

/// PIPELINE alone (no pool) is fine — nothing is being reused across cbs.
#[test]
fn pair2_pipeline_alone_is_accepted() {
    let f = ChunkFlags {
        pipeline: true,
        ..Default::default()
    };
    assert_eq!(
        f.resolve(false)
            .expect("pipeline alone has no reused buffer to race"),
        f
    );
}

/// The documented WAR: deferred.rs ~354 ("do NOT combine with DS4_CHUNK_PIPELINE —
/// the pool's cross-layer reuse assumes SEQUENTIAL layers; commit_pipelined races
/// the reused buffer") must be ENFORCED, not just commented.
#[test]
#[ignore = "unfixed: pool+PIPELINE is only a comment; POOL_SCRATCH is auto-set so a user \
            setting DS4_CHUNK_PIPELINE=1 forms the pair from the shipping path"]
fn hazard_pair2_pool_scratch_plus_pipeline_must_be_rejected() {
    let f = ChunkFlags {
        pool_scratch: true,
        pipeline: true,
        ..Default::default()
    };
    let err = f.resolve(false).expect_err(
        "DS4_CHUNK_POOL_SCRATCH=1 × DS4_CHUNK_PIPELINE=1 is a documented WAR and must be rejected",
    );
    assert!(
        err.0.contains("WAR"),
        "rejection must explain the race: {}",
        err.0
    );
}

/// PINGPONG is the sanctioned escape hatch for pool+PIPELINE (deferred.rs ~292-303),
/// validated at ce=1 only. With it, the pair resolves.
#[test]
#[ignore = "depends on the pool+PIPELINE rejection landing first"]
fn pair2_pingpong_unblocks_pool_plus_pipeline() {
    let f = ChunkFlags {
        pool_scratch: true,
        pipeline: true,
        pool_pingpong: true,
        ..Default::default()
    };
    assert_eq!(
        f.resolve(false)
            .expect("PINGPONG removes the pool+PIPELINE WAR"),
        f
    );
}

/// PAIR 3 — worse than PAIR 2: `commit_keep_open` imposes NO inter-cb ordering
/// (unlike `event_split`, which encodes a wait-for-event on the next cb) and never
/// calls `flip_pool_phase`, so PINGPONG cannot even help. `async_commit` is the
/// FIRST branch in the commit chain (single_buffer_encoder.rs ~4501), so it also
/// overrides the DS4_CHUNK_DRAIN_ALL safety that protects crossing chunks.
#[test]
#[ignore = "unfixed: DS4_CHUNK_COMMIT_ASYNC=1 + auto-set POOL_SCRATCH aliases pooled \
            scratch across concurrent cbs"]
fn hazard_pair3_pool_scratch_plus_commit_async_must_be_rejected() {
    let f = ChunkFlags {
        pool_scratch: true,
        commit_async: true,
        ..Default::default()
    };
    let err = f
        .resolve(false)
        .expect_err("POOL_SCRATCH × COMMIT_ASYNC must be rejected (unordered concurrent cbs)");
    assert!(
        err.0.contains("WAR"),
        "rejection must explain the race: {}",
        err.0
    );
}

/// The fast stack auto-sets POOL_SCRATCH. That is what turns "PIPELINE is not
/// defaulted" into a REACHABLE pair: the user only has to set the OTHER half.
/// If this ever stops being auto-set, the pair findings can be downgraded.
#[test]
fn src_pool_scratch_is_auto_set_by_the_fast_stack() {
    let region = prefill_flag_region();
    assert!(
        region.contains("DS4_CHUNK_POOL_SCRATCH"),
        "POOL_SCRATCH is no longer in the fast-stack auto-set list — re-rank the pool pair \
         hazards (they become user-must-set-BOTH rather than user-sets-ONE)"
    );
}

/// The pool's SEQUENTIAL-layers contract must stay written down next to the pool,
/// since the auto-set makes every in-flight-cb flag a latent partner for it.
#[test]
fn src_pool_scratch_documents_the_sequential_contract() {
    let s = crate_src("deferred.rs");
    assert!(
        s.contains("DS4_CHUNK_PIPELINE") && s.contains("WAR"),
        "deferred.rs no longer documents the pool × PIPELINE WAR"
    );
}

// ───────────────────────── cb-command-count budget (7075b7e6e, bug #2) ─────────────────────────

/// `note_cb_committed` must run at EVERY cb split/terminal, else (a) an oversized cb
/// on that path escapes the budget guard and can poison the queue, and (b) the
/// dispatch base is not reset, so the NEXT tracked cb over-counts by everything the
/// untracked commits encoded — with DS4_CB_CMD_BUDGET_HARD=1 that is a spurious panic.
/// `commit_pipelined` (and the sync `commit_wait_stage` / `drain_all_stage`, which are
/// the DEFAULT shipping path) currently do not call it.
#[test]
#[ignore = "unfixed: commit_pipelined / commit_wait_stage / drain_all_stage omit \
            note_cb_committed — the default path is unguarded and the terminal cb over-counts"]
fn hazard_every_commit_path_notes_the_cb_command_count() {
    let s = crate_src("deferred.rs");
    for f in ["commit_pipelined", "commit_wait_stage", "drain_all_stage"] {
        assert!(
            fn_body(&s, f).contains("note_cb_committed"),
            "{f} commits a cb without note_cb_committed: it escapes DS4_CB_CMD_BUDGET and \
             leaves cb_cmd_base unreset (the next tracked cb over-counts)"
        );
    }
}

/// The guard that IS wired must stay wired.
#[test]
fn src_cb_budget_guard_is_wired_on_the_event_and_terminal_paths() {
    let s = crate_src("deferred.rs");
    for f in ["commit_keep_open", "event_split", "wait_all_and_drop"] {
        assert!(
            fn_body(&s, f).contains("note_cb_committed"),
            "{f} lost its cb-command-count guard (7075b7e6e, bug #2)"
        );
    }
}

// ───────────────────────── loudness ─────────────────────────

/// A rejection must NAME both flags — the 6489bb2da lesson is that a silent
/// precedence pick is how the pair survived so long (and the "validated"
/// DS4_PREFILL_EVENT_AB argmax metric was blind to the damage).
#[test]
#[ignore = "depends on the rejections landing"]
fn hazard_rejections_are_loud_and_name_both_flags() {
    let cases = [
        ChunkFlags {
            commit_every: 2,
            event_pipeline: true,
            ..Default::default()
        },
        ChunkFlags {
            pool_scratch: true,
            pipeline: true,
            ..Default::default()
        },
        ChunkFlags {
            pool_scratch: true,
            commit_async: true,
            ..Default::default()
        },
    ];
    for f in cases {
        let err = f
            .resolve(true)
            .expect_err("known-unsafe pair must be rejected");
        assert!(
            err.0.matches("DS4_").count() >= 2,
            "rejection must name BOTH flags so the operator can act: {}",
            err.0
        );
    }
}

/// The default warning at single_buffer_encoder.rs ~4425 fires for ANY
/// `commit_every != 1`, including the engine's OWN auto-set ce=2 — telling the
/// operator the validated default "produces INCORRECT output". A channel that
/// cries wolf on the default is a channel nobody reads when a real pair fires.
#[test]
#[ignore = "unfixed: the ce!=1 warning fires on the engine's own default ce=2"]
fn hazard_commit_every_warning_does_not_fire_on_the_validated_default() {
    let s = crate_src("single_buffer_encoder.rs");
    let at = s
        .find("INVESTIGATION-ONLY")
        .expect("commit_every warning not found");
    let head = &s[at.saturating_sub(400)..at];
    assert!(
        head.contains("== 2") || head.contains("> 2") || head.contains(">= 4"),
        "the commit_every warning still fires at the auto-set ce=2 default and calls it \
         INCORRECT — narrow it to the genuinely-unvalidated packing (ce>2)"
    );
}
