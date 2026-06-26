//! Source-level coverage ratchets for the TWO recurring defect classes in this crate.
//!
//! ## Class A — the silent all-zero command-buffer fault
//!
//! A Metal command buffer can fault WITHOUT erroring: it completes with
//! `status=Complete` (NOT `Error`) but leaves its output buffer EXACTLY all-zero.
//! `assert_cb_ok` cannot see it. The mitigation is an all-zero check on every cb
//! readback that feeds token generation — `single_buffer_encoder::guard_cb_nonzero`
//! (a4b/7fe8cfef1) and `ChunkZeroFault` (prefill_chunk).
//!
//! ## Class B — "gated in ONE path, not its siblings"
//!
//! The guard (or an env gate that resizes a buffer) gets added to one path and its
//! siblings are forgotten. This is the DOMINANT failure mode here:
//!   - 7fe8cfef1 exists *only* because the zero-guard was added to one decode path
//!     and had to be RETROFITTED to MTP / spec-decode / GLM / trait-decode.
//!   - `DS4_MLA_LATENT` (5d8f92245) shrank the k_abs/v_abs rings to 4 bytes and
//!     gated the two DECODE paths but not `attention_prefill_batched`.
//!
//! ## Why these tests are source-level and not runtime
//!
//! A silent cb fault is a GPU-residency-pressure race — it is not synthesizable
//! CPU-only, and reproducing it needs the ~86 GB model plus a perturbed GPU. So we
//! assert the *invariant* instead: the coverage set is FROZEN. Each test compares
//! reality against an explicit list, in BOTH directions:
//!   - a NEW unguarded/ungated site  → test fails → guard it, or add it to the list
//!     with a written reason;
//!   - a FIXED site                  → test fails → delete it from the list.
//! That is what makes it a ratchet rather than a snapshot. Entries tagged
//! `LIVE BUG` are known-broken and are expected to be REMOVED (with the fix).
//!
//! CPU-only: pure text analysis of the checked-in sources. No Metal, no model, no
//! GPU. Safe to run anywhere, including while a GPU measurement is in flight.
//!
//! ## Related files — read before adding here, to avoid a fourth overlapping lint
//!
//! - `buffer_capacity_regression.rs` — proves ARITHMETICALLY that the one KNOWN ungated
//!   site (`attention_prefill_batched` under `DS4_MLA_LATENT`) overruns its ring. This
//!   file is the complement: it asserts no *additional* ring consumer goes ungated.
//! - `env_flag_semantics.rs` — per-site contract: `DS4_X=0` must DISABLE (presence-vs-value).
//!   Orthogonal to this file's cross-site check: that every reader of one flag agrees on
//!   the UNSET default. A flag can satisfy either and violate the other.
//! - `flag_pair_hazards.rs` — two individually-correct flags that race when COMBINED.

use std::collections::BTreeMap;
use std::path::PathBuf;

// ─────────────────────────────── source helpers ────────────────────────────────

fn crate_src(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join(file)
}

fn sibling_crate_src(krate: &str, file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .join(krate)
        .join("src")
        .join(file)
}

/// The file's PRODUCTION lines: everything before the first column-0 `#[cfg(test)]`.
/// Inline `mod tests` must never influence these ratchets.
fn production_lines(path: &PathBuf) -> Vec<String> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let all: Vec<String> = text.lines().map(str::to_string).collect();
    match all.iter().position(|l| l == "#[cfg(test)]") {
        Some(i) => all[..i].to_vec(),
        None => all,
    }
}

fn is_comment(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("//")
}

const FN_PREFIXES: [&str; 7] = [
    "fn ",
    "pub fn ",
    "pub(crate) fn ",
    "async fn ",
    "unsafe fn ",
    "pub unsafe fn ",
    "pub async fn ",
];

/// Split a file's production region into `(fn_name, first_line_1based, body)`.
///
/// Bodies are delimited header-to-next-header rather than by brace matching: these
/// files contain braces inside string literals (`format!("{what}: …")`), which naive
/// brace counting mis-balances. Header-to-header slightly over-reads the tail of the
/// last fn in an `impl`, which is conservative for "does this fn contain a guard?"
/// (it can only produce false NEGATIVES for the ratchet, never false alarms).
fn functions(path: &PathBuf) -> Vec<(String, usize, String)> {
    let lines = production_lines(path);
    let mut headers: Vec<(usize, String)> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim_start();
        if FN_PREFIXES.iter().any(|p| t.starts_with(p)) {
            let name = t
                .split("fn ")
                .nth(1)
                .unwrap_or("")
                .split('(')
                .next()
                .unwrap_or("")
                .split('<')
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            if !name.is_empty() {
                headers.push((i, name));
            }
        }
    }
    let mut out = Vec::new();
    for (j, (start, name)) in headers.iter().enumerate() {
        let end = headers.get(j + 1).map(|(s, _)| *s).unwrap_or(lines.len());
        out.push((name.clone(), start + 1, lines[*start..end].join("\n")));
    }
    out
}

/// Every call that commits a cb and pulls its output to the host.
const READBACK_MARKERS: [&str; 4] = [
    ".flush_and_read(",
    ".flush_and_read_multi(",
    ".flush_and_read_i32(",
    ".commit_wait_read_multi(",
];

fn readback_count(path: &PathBuf) -> usize {
    production_lines(path)
        .iter()
        .filter(|l| !is_comment(l) && READBACK_MARKERS.iter().any(|m| l.contains(m)))
        .count()
}

/// Does this code region carry an all-zero cb-fault guard?
fn has_zero_guard(body: &str) -> bool {
    body.contains("guard_cb_nonzero(")
        || body.contains("ChunkZeroFault")
        || body.contains("== 0.0)")
}

// ───────────────────────── 1. readback inventory ratchet ───────────────────────

/// FROZEN per-file count of production cb readbacks on the generation-feeding files.
///
/// Adding a readback to any of these files fails this test ON PURPOSE. That is the
/// only forcing function that makes an author ask "can this silently receive
/// all-zeros, and who notices?" — the question 7fe8cfef1 had to answer in arrears
/// for four separate paths at once. Bump the count only together with a guard, or
/// with a note in `KNOWN_UNGUARDED_*` below.
fn frozen_readback_inventory() -> BTreeMap<&'static str, usize> {
    BTreeMap::from([
        // 17 -> 19: two readbacks added by 533d0070e (GPU-router verify) that were never
        // ratcheted here. Both are safe: (1) the sel_db readback in the
        // DS4_GLM_GPU_ROUTER=verify branch is DIAGNOSTIC — gated (default off) and its result
        // is diffed against the host router then DISCARDED, so a zero cannot reach the token
        // stream; (2) the MoE `MoeOut::Host(flush_and_read)` fallback is the existing per-op
        // host path (already how the non-chained MoE returned). No new readbacks in the
        // 2026-07-16 latent-default / ring-attribution work (its un-fuse readback was reverted).
        ("glm5_stream_metal.rs", 19),
        ("single_buffer_encoder.rs", 21),
        ("compressor.rs", 4),
        ("batched_decode.rs", 1),
        ("mtp_bundle.rs", 1),
        ("deferred.rs", 7),
    ])
}

#[test]
fn production_readback_inventory_is_frozen() {
    let mut drift = Vec::new();
    for (file, want) in frozen_readback_inventory() {
        let got = readback_count(&crate_src(file));
        if got != want {
            drift.push(format!(
                "  {file}: {want} frozen → {got} actual ({:+})",
                got as i64 - want as i64
            ));
        }
    }
    assert!(
        drift.is_empty(),
        "cb-readback inventory drifted:\n{}\n\n\
         A cb readback can SILENTLY return all-zeros (status=Complete, not Error).\n\
         If you ADDED one: guard it with `single_buffer_encoder::guard_cb_nonzero(&v, \"what\")`\n\
         if it feeds generation, then bump the frozen count here. If it is diagnostic-only\n\
         or the zero cannot reach the token stream, bump the count and say why in a comment.\n\
         If you REMOVED one: just lower the count.",
        drift.join("\n")
    );
}

// ────────────────────── 2. the guard itself must keep existing ─────────────────

#[test]
fn guard_cb_nonzero_exists_and_is_still_wired() {
    let sbe = production_lines(&crate_src("single_buffer_encoder.rs")).join("\n");
    assert!(
        sbe.contains("pub fn guard_cb_nonzero("),
        "single_buffer_encoder::guard_cb_nonzero was removed — it is the shared core of \
         every silent-cb-fault guard (7fe8cfef1)."
    );
    assert!(
        sbe.contains("ChunkZeroFault"),
        "ChunkZeroFault (the only MID-CHAIN zero guard in the codebase, covering chunk \
         prefill KV/COMP) was removed."
    );

    // The retrofit of 7fe8cfef1 landed guards in these three files. If a file drops to
    // zero guard call sites, the retrofit was reverted.
    for (file, min_calls) in [
        ("single_buffer_encoder.rs", 2usize),
        ("glm5_stream_metal.rs", 2),
        ("mtp_bundle.rs", 1),
    ] {
        let calls = production_lines(&crate_src(file))
            .iter()
            .filter(|l| {
                !is_comment(l)
                    && l.contains("guard_cb_nonzero(")
                    && !l.contains("pub fn guard_cb_nonzero(")
            })
            .count();
        assert!(
            calls >= min_calls,
            "{file}: {calls} guard_cb_nonzero call sites, expected >= {min_calls} \
             (the 7fe8cfef1 retrofit)."
        );
    }
}

// ───────────────── 3. decode dispatch arms — the Class-B ratchet ───────────────

/// `decode_runner::run_argmax_timed` dispatches on `(fast, full_logits)` to FOUR
/// encoder entries. 7fe8cfef1 guarded the arms it could see. These are the entries
/// that MUST carry a guard.
const DECODE_ENTRIES: [&str; 4] = [
    "decode_token_argmax",               // (false,false) arm
    "decode_token_batched",              // (false,true)  arm
    "decode_token_via_first_half",       // (true, true)  arm
    "decode_first_half_to_final_hidden", // shared tail of the fast arms
];

/// KNOWN DEBT — decode entries with NO all-zero guard.
///
/// `decode_token_resident_tail` (and its only caller `decode_token_via_first_half_argmax`)
/// is the `(fast=true, full_logits=false)` arm — i.e. the DEFAULT of
/// `decode_runner::run_argmax_timed`, since `DS4_FAST_DECODE != "0"` and
/// `DS4_FULL_LOGITS != "1"` both default that way, and `DS4_RESIDENT_TAIL != "0"`
/// routes into the resident tail whenever the HC head + q8 lm-head are present.
///
/// It was missed by the 7fe8cfef1 retrofit for a STRUCTURAL reason, not an oversight:
/// it never brings an f32 across to the host. The argmax runs in-scope on the GPU and
/// only the 4-byte token id is read back (`flush_and_read_i32(&token_db)[0]`), so
/// `guard_cb_nonzero(&[f32])` has nothing to inspect. A faulted tail cb zeroes
/// `logits`, GPU-argmax over all-zeros returns index 0, and the caller gets token 0
/// (EOS/BOS) with no error — the "HTTP 200, 0 tokens streamed" signature that
/// 35e6adde5 had to paper over at the SERVER layer.
///
/// Reachable from `ds4_infer` (main.rs) and the `lean_long_prompt_regression` gate,
/// NOT from ds4-server (`DecodeSession` uses `decode_token_via_first_half`, guarded).
///
/// FIX: guard `logits` in-scope before the argmax, or read back a cheap nonzero
/// witness (e.g. the max logit) alongside the token id. Then delete these entries.
const KNOWN_UNGUARDED_DECODE_ENTRIES: [&str; 2] = [
    "decode_token_resident_tail",
    "decode_token_via_first_half_argmax",
];

#[test]
fn every_decode_dispatch_arm_is_zero_guarded() {
    let fns = functions(&crate_src("single_buffer_encoder.rs"));
    let mut missing = Vec::new();
    for want in DECODE_ENTRIES {
        let found: Vec<_> = fns.iter().filter(|(n, _, _)| n.as_str() == want).collect();
        assert!(
            !found.is_empty(),
            "decode entry `{want}` not found in single_buffer_encoder.rs — if it was \
             renamed, update DECODE_ENTRIES (and re-check that the new name is guarded)."
        );
        for (_, line, body) in found {
            if !has_zero_guard(body) {
                missing.push(format!("  {want} @ single_buffer_encoder.rs:{line}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "decode dispatch arm(s) lost their silent-cb-fault guard:\n{}\n\n\
         A faulted cb yields all-zero output with status=Complete → argmax picks token 0 \
         → a garbage/empty token stream with no error. Restore \
         `guard_cb_nonzero(&final_hidden|&logits, \"…\")`. This is exactly the regression \
         7fe8cfef1 fixed once already.",
        missing.join("\n")
    );
}

#[test]
fn known_unguarded_decode_entries_are_still_exactly_the_known_ones() {
    let fns = functions(&crate_src("single_buffer_encoder.rs"));
    for want in KNOWN_UNGUARDED_DECODE_ENTRIES {
        let found: Vec<_> = fns.iter().filter(|(n, _, _)| n.as_str() == want).collect();
        assert!(
            !found.is_empty(),
            "`{want}` vanished — update KNOWN_UNGUARDED_DECODE_ENTRIES."
        );
        for (_, line, body) in found {
            assert!(
                !has_zero_guard(body),
                "`{want}` @ single_buffer_encoder.rs:{line} is now GUARDED — good. \
                 Remove it from KNOWN_UNGUARDED_DECODE_ENTRIES so the ratchet holds the \
                 new ground.",
            );
        }
    }
}

// ──────────── 4. DS4_MLA_LATENT — allocator/consumer agreement (Class B) ───────

/// Any function touching the k_abs/v_abs rings MUST agree with the allocator about
/// whether they exist. `Glm5KvCacheGpu::new` shrinks both rings to a 1-element
/// placeholder under `DS4_MLA_LATENT` (11.3 GB → 4 bytes @ctx=3000); a consumer that
/// does not gate on the flag will size a `DeferredBuf` at `nh * cap * qk_nope` over a
/// 4-byte allocation.
const K_ABS_RING_CONSUMERS: [&str; 2] =
    ["attention_prefill_batched", "attention_decode_step_metal"];

/// KNOWN DEBT — LIVE BUG (introduced 2026-07-14, on top of 5d8f92245).
///
/// `attention_prefill_batched` gates its absorb-into-rings on `kb_tt == q8 && vb_tt == q8`
/// ONLY — it never reads `DS4_MLA_LATENT`. Under `DS4_MLA_LATENT=1` with a prompt
/// short enough to skip the DSA gather (`n_kv <= cfg.index_topk`) it will:
///   1. `encode_glm_absorb_q8_0_into(.., k_abs_ring, ..)` → write `nh*cap*qk_nope` f32
///      into a 4-byte buffer, and the same for v_abs (~11 GB of OOB writes); then
///   2. wrap the 4-byte buffer in `DeferredBuf::from_external_buffer(.., nh*cap*qk_nope)`,
///      which does NOT validate the length against the allocation.
///
/// FIX: thread the same `latent_mode` predicate the decode path uses (glm5_stream_metal.rs
/// ~2912) into `use_cache`, and give `attention_prefill_batched` the latent branch —
/// `encode_glm_qk_lowrank` + `encode_glm_mla_attn_latent` over `kv_latent_ring` — so it
/// never touches the rings in latent mode. Then delete this entry.
// PAID OFF 2026-07-14 (b07f6254f): `attention_prefill_batched` now gates on DS4_MLA_LATENT.
// It was the only k_abs consumer that disagreed with the allocator — the flag shrinks the
// rings to a 1-element placeholder and that path kept absorbing ~195 MB/layer into them.
// Empty = every consumer agrees. Adding an entry here is admitting a live OOB; don't.
const KNOWN_UNGATED_K_ABS_CONSUMERS: [&str; 0] = [];

fn gates_mla_latent(body: &str) -> bool {
    body.contains("DS4_MLA_LATENT") || body.contains("latent_mode")
}

#[test]
fn mla_latent_allocator_still_shrinks_the_rings() {
    // If this stops being true the consumer-agreement test below is meaningless.
    let fns = functions(&crate_src("glm5_stream_metal.rs"));
    let (_, line, body) = fns
        .iter()
        .find(|(n, _, b)| n.as_str() == "new" && b.contains("k_abs:") && b.contains("v_abs:"))
        .expect("Glm5KvCacheGpu::new not found in glm5_stream_metal.rs");
    assert!(
        gates_mla_latent(body),
        "Glm5KvCacheGpu::new @ glm5_stream_metal.rs:{line} no longer reads DS4_MLA_LATENT. \
         If the flag was retired, drop this whole section; if the allocation moved, point \
         these tests at the new site."
    );
}

#[test]
fn every_k_abs_ring_consumer_agrees_with_the_allocator() {
    let fns = functions(&crate_src("glm5_stream_metal.rs"));

    // The set of ring consumers is itself frozen: a NEW fn touching the rings must be
    // gated (or consciously listed), else it inherits the OOB.
    let actual: Vec<&str> = fns
        .iter()
        .filter(|(_, _, b)| b.contains("k_abs_ring") || b.contains("v_abs_ring"))
        .map(|(n, _, _)| n.as_str())
        .collect();
    for n in &actual {
        assert!(
            K_ABS_RING_CONSUMERS.contains(n),
            "new k_abs/v_abs ring consumer `{n}` in glm5_stream_metal.rs. Under \
             DS4_MLA_LATENT the rings are a 4-byte placeholder — gate on `latent_mode` \
             or you will write ~11 GB out of bounds. Then add it to K_ABS_RING_CONSUMERS."
        );
    }

    let mut ungated = Vec::new();
    for (name, line, body) in &fns {
        if !(body.contains("k_abs_ring") || body.contains("v_abs_ring")) {
            continue;
        }
        if !gates_mla_latent(body) {
            ungated.push((name.as_str(), *line));
        }
    }

    for (name, line) in &ungated {
        assert!(
            KNOWN_UNGATED_K_ABS_CONSUMERS.contains(name),
            "`{name}` @ glm5_stream_metal.rs:{line} reads/writes the k_abs/v_abs rings \
             but never gates on DS4_MLA_LATENT, while Glm5KvCacheGpu::new shrinks those \
             rings to 4 bytes under that flag. This is an out-of-bounds GPU write, not a \
             wrong number. Gate it, or list it in KNOWN_UNGATED_K_ABS_CONSUMERS with a \
             reason."
        );
    }
    for known in KNOWN_UNGATED_K_ABS_CONSUMERS {
        assert!(
            ungated.iter().any(|(n, _)| *n == known),
            "`{known}` now gates on DS4_MLA_LATENT — the LIVE BUG is fixed. Remove it from \
             KNOWN_UNGATED_K_ABS_CONSUMERS."
        );
    }
}

// ───────── 5. size/layout flags: allocator and consumers must agree ────────────

/// Flags that change a BUFFER SIZE / LAYOUT / ALLOCATION rather than just perf. For
/// these, every read site must agree on the default (what happens when the var is
/// UNSET) — a site that defaults the other way will size or index a buffer under a
/// different assumption than the allocator did.
const SIZE_LAYOUT_FLAGS: [&str; 6] = [
    "DS4_MLA_LATENT",
    "DS4_KABS_CACHE",
    "DS4_CHUNK_POOL_SCRATCH",
    "DS4_MOE_MID_F16",
    "DS4_RESIDENT_TAIL",
    "DS4_GPU_INDEXER",
];

/// Default when the variable is UNSET, inferred from the read pattern.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum Default_ {
    On,
    Off,
    Unknown,
}

fn default_polarity(line: &str) -> Default_ {
    // `.map(|v| v != "0").unwrap_or(true)`  → unset = ON
    // `.ok().as_deref() != Some("0")`       → unset = ON
    // `.as_deref() != Ok("0")`              → unset = ON
    // `.is_err()`                           → unset = ON  (guard-style: set ⇒ disabled)
    // `.ok().as_deref() == Some("1")`       → unset = OFF
    // `.as_deref() == Ok("1")`              → unset = OFF
    // `.is_ok()`                            → unset = OFF
    let on = line.contains("unwrap_or(true)")
        || line.contains("!= Some(\"0\")")
        || line.contains("!= Ok(\"0\")")
        || line.contains(".is_err()");
    let off = line.contains("unwrap_or(false)")
        || line.contains("== Some(\"1\")")
        || line.contains("== Ok(\"1\")")
        || line.contains(".is_ok()");
    match (on, off) {
        (true, false) => Default_::On,
        (false, true) => Default_::Off,
        _ => Default_::Unknown,
    }
}

/// KNOWN DEBT — size/layout flags whose read sites disagree on the default ON PURPOSE.
/// Empty today: every flag in `SIZE_LAYOUT_FLAGS` currently agrees with itself.
const KNOWN_DIVERGENT_FLAG_DEFAULTS: [&str; 0] = [];

fn flag_sites(flag: &str) -> Vec<(String, usize, String)> {
    let mut out = Vec::new();
    for (krate, file) in [
        ("ds4_metal", "glm5_stream_metal.rs"),
        ("ds4_metal", "single_buffer_encoder.rs"),
        ("ds4_metal", "deferred.rs"),
        ("ds4_metal", "decode_runner.rs"),
        ("ds4_metal", "compressor.rs"),
        ("ds4_metal", "macos.rs"),
        ("ds4_metal", "glm5_metal.rs"),
        ("ds4_engine", "attn_dispatch.rs"),
        ("ds4_engine", "decode_step.rs"),
    ] {
        let path = if krate == "ds4_metal" {
            crate_src(file)
        } else {
            sibling_crate_src(krate, file)
        };
        if !path.exists() {
            continue;
        }
        let needle = format!("var(\"{flag}\")");
        for (i, l) in production_lines(&path).iter().enumerate() {
            if l.contains(&needle) && !is_comment(l) && !l.contains("set_var") {
                out.push((format!("{krate}/src/{file}"), i + 1, l.clone()));
            }
        }
    }
    out
}

#[test]
fn size_and_layout_flags_have_one_default_across_all_readers() {
    let mut problems = Vec::new();
    for flag in SIZE_LAYOUT_FLAGS {
        let sites = flag_sites(flag);
        if sites.len() < 2 {
            continue; // single reader cannot disagree with itself
        }
        let polarities: Vec<(Default_, &str, usize)> = sites
            .iter()
            .map(|(f, l, src)| (default_polarity(src), f.as_str(), *l))
            .filter(|(p, _, _)| *p != Default_::Unknown)
            .collect();
        let mut distinct: Vec<Default_> = polarities.iter().map(|(p, _, _)| *p).collect();
        distinct.sort_by_key(|p| format!("{p:?}"));
        distinct.dedup();
        if distinct.len() > 1 && !KNOWN_DIVERGENT_FLAG_DEFAULTS.contains(&flag) {
            let detail: Vec<String> = polarities
                .iter()
                .map(|(p, f, l)| format!("      {f}:{l} → unset = {p:?}"))
                .collect();
            problems.push(format!("  {flag}:\n{}", detail.join("\n")));
        }
    }
    assert!(
        problems.is_empty(),
        "size/layout flag(s) read with CONFLICTING defaults:\n{}\n\n\
         These flags change a buffer's SIZE or LAYOUT. When the allocator and a reader \
         disagree about the unset default, the reader indexes an extent the allocator \
         never allocated — an out-of-bounds GPU access, not a wrong number (cf. \
         DS4_MLA_LATENT / attention_prefill_batched). Make every site read the flag \
         through ONE shared helper.",
        problems.join("\n")
    );
}

/// The polarity detector must not be vacuous: if `default_polarity` silently stopped
/// recognising these patterns, `size_and_layout_flags_have_one_default_across_all_readers`
/// would pass for every flag forever.
///
/// `DS4_CHUNK_MULTI` is the live probe — it genuinely disagrees across its readers:
///   decode_runner.rs:1719  `.as_deref() != Ok("0")`         → unset = ON
///   decode_runner.rs:1759  `.is_err()`                      → unset = ON
///   single_buffer_encoder.rs:2090/2627/3031 `== Some("1")`  → unset = OFF
///
/// It is not in `SIZE_LAYOUT_FLAGS` because it selects a SCHEDULING path (whether the
/// batched chunk cores run for `chunk_start > 0`), not a buffer size, so the mismatch
/// cannot go out of bounds. It is reconciled at runtime only because
/// `decode_runner.rs:1760` does `set_var("DS4_CHUNK_MULTI", "1")` before calling the
/// encoder — i.e. the default is carried by a process-global side channel rather than
/// by the code. Any caller reaching `single_buffer_encoder` WITHOUT going through
/// `decode_runner`'s auto-config silently gets the opposite default.
#[test]
fn flag_polarity_detector_is_not_vacuous() {
    let sites = flag_sites("DS4_CHUNK_MULTI");
    assert!(
        sites.len() >= 2,
        "DS4_CHUNK_MULTI read sites vanished — pick another known-divergent probe, or the \
         polarity tests above are vacuous."
    );
    let mut distinct: Vec<Default_> = sites
        .iter()
        .map(|(_, _, src)| default_polarity(src))
        .filter(|p| *p != Default_::Unknown)
        .collect();
    distinct.sort_by_key(|p| format!("{p:?}"));
    distinct.dedup();
    assert!(
        distinct.len() > 1,
        "`default_polarity` no longer detects the known DS4_CHUNK_MULTI default mismatch \
         ({distinct:?}). Either the flag was unified (good — pick a new probe) or the \
         detector is broken (bad — every flag test above is now vacuously green)."
    );
}

// ─────────── 6. ds4-server: every prefill entry needs fault recovery ───────────

/// KNOWN DEBT — LIVE BUG. `gen.rs` has THREE prefill entrypoints; only the first got
/// the silent-fault recovery loop (35e6adde5 + b38de50bf).
///
///   - `DecodeSession`     (DS4 Flash) → full recovery loop: retries on `Err` OR
///     all-zero first-token logits, forcing `DS4_PREFILL_PERTOKEN` on the retry.
///   - `GlmDecodeSession`  (GLM-5.2)   → `if let Err(e) = session.prefill(..)` only.
///   - `QwenDecodeSession` (Qwen2)     → `if let Err(e) = session.prefill(..)` only.
///
/// The GLM and Qwen arms are verbatim the PRE-35e6adde5 shape. GLM at least bails
/// (its per-step `guard_cb_nonzero` at glm5_stream_metal.rs ~3356 turns a fault into
/// an Err → HTTP 500, no retry). Qwen is fully exposed: `qwen2_decode_step` has no
/// guard anywhere, so a faulted prefill yields all-zero logits → argmax = token 0 →
/// "HTTP 200, 0 tokens streamed" — the exact bug 35e6adde5 fixed for DS4 Flash.
///
/// FIX: hoist the recovery loop into one helper generic over the three sessions (all
/// expose `prefill(&[i32]) -> Result<()>` and `logits() -> &[f32]`), and call it from
/// all three. Then delete these entries.
// PAID OFF 2026-07-14 (de01dd5b4): GLM and Qwen prefill now detect all-zero logits, retry,
// and then fail loudly — 35e6adde5 had guarded only DecodeSession, leaving Qwen2 (the Starter
// model shipping on every Mac) returning HTTP 200 with 0 tokens, silently.
// Empty = all three entrypoints recover. An entry here is a shipping silent-failure path.
const KNOWN_UNRECOVERED_SERVER_PREFILLS: [&str; 0] = [];

const ALL_SERVER_SESSIONS: [&str; 3] = ["DecodeSession", "GlmDecodeSession", "QwenDecodeSession"];

/// A prefill call is "recovered" if an all-zero logits check appears within this many
/// lines of it (the recovery loop in gen.rs spans ~30 lines).
const RECOVERY_WINDOW: usize = 32;

fn server_prefill_recovery() -> BTreeMap<&'static str, bool> {
    let gen = sibling_crate_src("ds4_server", "gen.rs");
    let lines = production_lines(&gen);
    let mut out = BTreeMap::new();
    for session in ALL_SERVER_SESSIONS {
        let ctor = format!("{session}::new(");
        let at = lines
            .iter()
            .position(|l| l.contains(&ctor) && !is_comment(l));
        let recovered = match at {
            None => panic!(
                "`{session}::new(` not found in ds4_server/src/gen.rs — if a session was \
                 renamed or removed, update ALL_SERVER_SESSIONS."
            ),
            Some(i) => {
                let end = (i + RECOVERY_WINDOW).min(lines.len());
                lines[i..end]
                    .iter()
                    .any(|l| l.contains("== 0.0)") && l.contains("all("))
            }
        };
        out.insert(session, recovered);
    }
    out
}

#[test]
fn every_server_prefill_entrypoint_recovers_from_a_silent_fault() {
    let rec = server_prefill_recovery();
    let mut missing = Vec::new();
    for (session, recovered) in &rec {
        if !recovered && !KNOWN_UNRECOVERED_SERVER_PREFILLS.contains(session) {
            missing.push(*session);
        }
    }
    assert!(
        missing.is_empty(),
        "ds4_server/src/gen.rs: prefill entrypoint(s) {missing:?} lost their silent-cb-fault \
         recovery. A faulted prefill cb returns all-zero logits with status=Complete → \
         argmax = token 0 (EOS) → HTTP 200 with 0 tokens streamed. Restore the retry loop \
         (35e6adde5 / b38de50bf)."
    );
}

#[test]
fn known_unrecovered_server_prefills_are_still_unrecovered() {
    let rec = server_prefill_recovery();
    for session in KNOWN_UNRECOVERED_SERVER_PREFILLS {
        assert!(
            !rec[session],
            "`{session}` in ds4_server/src/gen.rs now has silent-fault recovery — the LIVE \
             BUG is fixed. Remove it from KNOWN_UNRECOVERED_SERVER_PREFILLS."
        );
    }
    // The DS4 Flash arm is the one that HAS the loop; if it regresses, the test above
    // catches it — assert here that our detector actually detects it, so a broken
    // detector can never make the whole section vacuously green.
    assert!(
        rec["DecodeSession"],
        "the recovery-loop detector no longer sees the DecodeSession retry loop that \
         35e6adde5/b38de50bf added — the detector is broken, so every other assertion in \
         this section is vacuous. Fix `server_prefill_recovery`."
    );
}
