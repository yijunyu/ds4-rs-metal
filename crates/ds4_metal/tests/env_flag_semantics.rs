//! SHAPE A guard: `DS4_*=0` must DISABLE, never enable.
//!
//! Motivated by c40535166 ("value-aware prefill env"), where `DS4_PREFILL_CHUNK=0`
//! — a caller *disabling* chunk — silently selected chunk, because the code tested
//! for the variable's PRESENCE rather than its VALUE.
//!
//! This repo has an established, dominant convention for boolean DS4_* flags:
//!
//! ```ignore
//! std::env::var("DS4_X").map(|v| v != "0").unwrap_or(default)
//! ```
//!
//! (~20 sites: `DS4_LEAN_WEIGHTS`, `DS4_KABS_CACHE`, `DS4_MOE_GROUPED`,
//! `DS4_PREFILL_BATCHED`, `DS4_Q8_PROJ`, …), and the docs/scripts are written in
//! that dialect throughout (`DS4_FLASH_SCRATCH_REUSE=0`, `DS4_CHUNK_EVENT_ORDER=0`,
//! `DS4_MLA_LATENT=0`, `DS4_CHAIN=0`, `DS4_GPU_INDEXER=0`, …). Any flag that
//! instead uses `.is_ok()` / `.is_some()` therefore reads BACKWARDS to every user
//! who has internalised that convention: `FLAG=0` turns the thing ON.
//!
//! These tests are CPU-only: no Metal, no model, no GPU. The lint is a source scan.
//!
//! Run:  cargo test --test env_flag_semantics
//! Lint: cargo test --test env_flag_semantics -- --ignored

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

// ─────────────────────────────────────────────────────────────────────────────
// The contract a shared helper must satisfy.
// ─────────────────────────────────────────────────────────────────────────────

/// Reference semantics for the proposed shared helper
/// `ds4_engine::env_flag::flag_enabled(name, default)`.
///
/// This is the SPEC. When the helper lands, delete this and import the real one —
/// the assertions below should pass unchanged.
fn flag_enabled_ref(raw: Option<&str>, default: bool) -> bool {
    match raw {
        None => default,
        // Empty string = "present but no value" (`env X= cmd`). Treat as an
        // explicit enable, matching `.is_some()` for the only case where the two
        // idioms sensibly agree.
        Some("") => true,
        Some(v) => {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no"))
        }
    }
}

#[test]
fn flag_zero_disables_regardless_of_default() {
    // The whole point: "0" is OFF, whatever the default is.
    assert!(
        !flag_enabled_ref(Some("0"), true),
        "X=0 must disable a default-on flag"
    );
    assert!(
        !flag_enabled_ref(Some("0"), false),
        "X=0 must disable a default-off flag"
    );
    // ...and the common spellings a user or script would reach for.
    assert!(!flag_enabled_ref(Some("false"), true));
    assert!(!flag_enabled_ref(Some("FALSE"), true));
    assert!(!flag_enabled_ref(Some("no"), true));
    assert!(
        !flag_enabled_ref(Some(" 0 "), true),
        "surrounding whitespace must not re-enable"
    );
}

#[test]
fn flag_one_enables_and_unset_takes_default() {
    assert!(
        flag_enabled_ref(Some("1"), false),
        "X=1 must enable a default-off flag"
    );
    assert!(flag_enabled_ref(Some("1"), true));
    assert!(
        flag_enabled_ref(Some("8192"), false),
        "a non-zero value enables"
    );
    assert!(
        flag_enabled_ref(None, true),
        "unset must fall through to the default"
    );
    assert!(
        !flag_enabled_ref(None, false),
        "unset must fall through to the default"
    );
}

#[test]
fn presence_only_idiom_disagrees_with_the_contract_at_zero() {
    // Pins the exact defect class. `.is_some()` is TRUE for "0" — the bug.
    let raw = Some("0");
    assert!(
        raw.is_some(),
        "presence-only sees X=0 as ENABLED (this is the bug)"
    );
    assert!(
        !flag_enabled_ref(raw, false),
        "value-aware sees X=0 as DISABLED (correct)"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Source lint: no presence-only checks on boolean-named DS4_* flags.
// ─────────────────────────────────────────────────────────────────────────────

/// Flags where presence-only is genuinely fine: they gate ONLY stderr output
/// (dumps/traces/profiles). `FLAG=0` printing a diagnostic is cosmetic — it
/// cannot change numerics, routing, footprint, or throughput.
///
/// Nothing that changes BEHAVIOUR belongs here. Adding a behavioural flag to
/// this list re-opens the c40535166 defect class.
const PRESENCE_ONLY_ALLOWLIST: &[&str] = &[
    "DS4_GLM_PROF",
    "DS4_LOG_ROUTING",
    "DS4_ATTN_TRACE",
    "DS4_DUMP_BIAS_LOAD",
    "DS4_DUMP_ROUTING_TABLE",
    "DS4_DUMP_HASH_ROUTING",
    "DS4_DUMP_HC_INTERNALS",
    "DS4_DUMP_FLASH_Q",
    "DS4_MOE_SLAB_PROF",
    "DS4_CUDA_PREFILL_KPROF",
    "DS4_CUDA_CHUNK_PLAN",
    "DS4_CUDA_INDEXER_DBG",
];

/// The behavioural flags CONVERTED to the value-aware helper. Each was a live
/// `FLAG=0`-enables-it bug; each is now `flag_enabled(name, false)`.
///
/// This list is a RATCHET, not a to-do: `converted_flags_stay_value_aware` asserts none
/// of them ever regresses to presence-only. Add to it as more are converted; never remove.
///
/// Two of these were NOT in the original hand-written enumeration, and both were found by
/// reading the sites rather than trusting the list:
///   * `DS4_ZERO_ROUTED_MOE` — OR'd on the SAME LINE as a listed flag
///     (`macos.rs:8569`), 3 sites, behavioural (zeroes the routed MoE contribution).
///     The enumeration had the very defect it was enumerating: one site, not its sibling.
///   * `DS4_NO_ZERO_HIDDEN_GUARD` — 5 sites, and it gates the all-zero SAFETY GUARDS
///     (`guard_cb_nonzero`, the spec-decode assert, the logits bail). `=0`, the obvious
///     way to say "keep the guard", DISABLED it — the worst direction for this flag,
///     since those guards catch the silent all-zeros class (b6e4f1dc5: HTTP 200, empty body).
const CONVERTED_FLAGS: &[&str] = &[
    "DS4_MOE_CPU_VIA_DEQUANT",
    "DS4_ZERO_ROUTED_MOE",
    "DS4_METAL_NO_RESIDENCY",
    "DS4_DISABLE_COMPRESSOR",
    "DS4_DISABLE_FFN",
    "DS4_MTP_ACCEPT",
    "DS4_MOE_TWOTIER",
    "DS4_MOE_CPU",
    "DS4_MOE_BOUND",
    "DS4_MOE_ADDR",
    "DS4_MOE_SLOTS",
    "DS4_MOE_SHARDBUF",
    "DS4_MOE_SLAB",
    "DS4_MOE_FAST",
    "DS4_MOE_INDEXED",
    "DS4_NO_ZERO_HIDDEN_GUARD",
];

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Violation {
    flag: String,
    file: String,
    line: usize,
}

/// Find presence-only env checks on `DS4_*` in one source string.
///
/// Matches `env::var("DS4_X").is_ok()` / `.is_err()` and
/// `env::var_os("DS4_X").is_some()` / `.is_none()`, allowing whitespace between
/// the call and the predicate (rustfmt splits these across lines). Skips `//`
/// comment lines so prose about a flag never trips the lint.
fn scan_source(src: &str) -> Vec<(String, usize)> {
    // Join lines so a rustfmt-wrapped `.is_ok()` still matches, while keeping a
    // byte-offset → line-number map.
    let mut line_starts = vec![0usize];
    for (i, b) in src.bytes().enumerate() {
        if b == b'\n' {
            line_starts.push(i + 1);
        }
    }
    let line_of = |off: usize| -> usize {
        match line_starts.binary_search(&off) {
            Ok(i) => i + 1,
            Err(i) => i,
        }
    };
    // Blank out comment lines (replace with spaces, preserving BYTE offsets).
    //
    // One space per *char* would corrupt the offset map: this codebase's comments are full
    // of multi-byte characters, and a 3-byte char replaced by a 1-byte space shrinks the
    // buffer, so every line number reported after such a comment drifts. That was live: the
    // lint reported DS4_ASPLIT_DBG at decode_runner.rs:725 (actually 728) and DS4_CAP at
    // deferred.rs:7450 (actually 7466), the drift growing with file position. A lint whose
    // locations are wrong sends every reader to the wrong code. Pad by len_utf8().
    let mut cleaned = String::with_capacity(src.len());
    for line in src.split_inclusive('\n') {
        if line.trim_start().starts_with("//") {
            for c in line.chars() {
                if c == '\n' {
                    cleaned.push('\n');
                } else {
                    for _ in 0..c.len_utf8() {
                        cleaned.push(' ');
                    }
                }
            }
        } else {
            cleaned.push_str(line);
        }
    }
    debug_assert_eq!(
        cleaned.len(),
        src.len(),
        "comment blanking must preserve byte offsets"
    );

    let mut out = Vec::new();
    for pat in ["env::var(\"DS4_", "env::var_os(\"DS4_"] {
        let mut from = 0usize;
        while let Some(rel) = cleaned[from..].find(pat) {
            let start = from + rel;
            let name_start = start + pat.len() - "DS4_".len();
            let Some(q) = cleaned[name_start..].find('"') else {
                break;
            };
            let flag = cleaned[name_start..name_start + q].to_string();
            let after = &cleaned[name_start + q..];
            // Look only at the immediate continuation, not the rest of the file.
            let window = &after[..after.len().min(80)];
            // Wider slice ONLY for the default-seeding probe: the `set_var` lands on the next
            // line, past the 80-char idiom window above.
            let seed_window = &after[..after.len().min(260)];
            let compact: String = window.chars().filter(|c| !c.is_whitespace()).collect();
            let presence_only = compact.starts_with("\").is_ok()")
                || compact.starts_with("\").is_err()")
                || compact.starts_with("\").is_some()")
                || compact.starts_with("\").is_none()");
            // DEFAULT-SEEDING is not a semantic read, and presence is the RIGHT question:
            //
            //     if std::env::var("DS4_PREFILL_CHUNK").is_err() {
            //         std::env::set_var("DS4_PREFILL_CHUNK", "8192");   // install a default
            //     }
            //
            // "did the operator choose?" — the real read happens elsewhere and IS value-aware
            // (decode_runner.rs:1714 parses the value; DS4_CHUNK_EVENT_ORDER's consumer at
            // single_buffer_encoder.rs:59 tests `!= Some("0")`). Rewriting these to
            // flag_enabled() would be WRONG: it would make `FLAG=0` look unset and re-seed
            // the default over the operator's explicit choice.
            //
            // Detected mechanically: a `set_var("SAME_FLAG"` in the immediate continuation.
            let seeds_default = seed_window.contains(&format!("set_var(\"{flag}\""));
            if presence_only && !seeds_default && !flag.contains(char::is_whitespace) {
                out.push((flag, line_of(start)));
            }
            from = start + pat.len();
        }
    }
    out
}

/// The offset map must survive multi-byte characters in comments.
///
/// Regression: comment lines were blanked one space per CHAR, so a 3-byte char became a
/// 1-byte space and every line number after it drifted (DS4_ASPLIT_DBG was reported at
/// 725, actually 728; DS4_CAP at 7450, actually 7466). Verified to report line 2 instead
/// of 3 with the old code.
/// Default-seeding must NOT be flagged, and a real presence-only read still must be.
#[test]
fn scanner_exempts_default_seeding_but_not_real_reads() {
    let hits = scan_source(
        r#"
        if std::env::var("DS4_SEEDED").is_err() {
            std::env::set_var("DS4_SEEDED", "8192");
        }
        if std::env::var("DS4_REAL_BUG").is_ok() { do_the_thing(); }
        "#,
    );
    let flags: BTreeSet<&str> = hits.iter().map(|(f, _)| f.as_str()).collect();
    assert!(
        !flags.contains("DS4_SEEDED"),
        "default-seeding asks 'did the operator choose?' — presence is the right question, \
         and flag_enabled() would re-seed over an explicit FLAG=0"
    );
    assert!(
        flags.contains("DS4_REAL_BUG"),
        "a real presence-only read must still be caught"
    );
}

#[test]
fn scanner_line_numbers_survive_multibyte_comments() {
    let src = "// \u{2192} \u{2014} \u{26a0} \u{2264} multi-byte comment padding the offsets\n\
               // \u{26a0} another one \u{2192} with more \u{2264} bytes\n\
               let a = std::env::var(\"DS4_AFTER_UNICODE\").is_ok();\n";
    let hits = scan_source(src);
    assert_eq!(
        hits.len(),
        1,
        "should find exactly the one presence-only read"
    );
    assert_eq!(
        hits[0].1, 3,
        "flag is on line 3; a drifted offset map reports it earlier (this was the bug)"
    );
}

#[test]
fn scanner_detects_presence_only_and_ignores_value_aware() {
    // The scanner is verified against synthetic source, so it is trustworthy
    // independent of what the repo currently contains.
    let hits = scan_source(
        r#"
        let a = std::env::var("DS4_BAD_ONE").is_ok();
        let b = std::env::var_os("DS4_BAD_TWO").is_some();
        let c = std::env::var("DS4_BAD_THREE")
            .is_ok();
        // std::env::var("DS4_IN_A_COMMENT").is_ok() -- prose, must not count
        let d = std::env::var("DS4_GOOD_ONE").map(|v| v != "0").unwrap_or(true);
        let e = std::env::var("DS4_GOOD_TWO").ok().as_deref() == Some("1");
        let f = std::env::var("DS4_GOOD_THREE").ok().and_then(|s| s.parse::<u32>().ok());
        "#,
    );
    let flags: BTreeSet<&str> = hits.iter().map(|(f, _)| f.as_str()).collect();
    assert!(flags.contains("DS4_BAD_ONE"), "must catch .is_ok()");
    assert!(flags.contains("DS4_BAD_TWO"), "must catch .is_some()");
    assert!(
        flags.contains("DS4_BAD_THREE"),
        "must catch a wrapped .is_ok()"
    );
    assert!(
        !flags.contains("DS4_IN_A_COMMENT"),
        "must not flag comments"
    );
    assert!(
        !flags.contains("DS4_GOOD_ONE"),
        "value-aware map(!=0) is correct"
    );
    assert!(
        !flags.contains("DS4_GOOD_TWO"),
        "value-aware ==Some(\"1\") is correct"
    );
    assert!(
        !flags.contains("DS4_GOOD_THREE"),
        "parsed values are not boolean flags"
    );
}

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <root>/crates/ds4_metal
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("repo root")
        .to_path_buf()
}

fn rs_files_under(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            rs_files_under(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// Scan every crate's `src/` (NOT `tests/` — tests set vars deliberately).
fn collect_violations() -> BTreeSet<Violation> {
    let root = repo_root();
    let mut files = Vec::new();
    let Ok(rd) = std::fs::read_dir(root.join("crates")) else {
        panic!("cannot read {}/crates", root.display())
    };
    for e in rd.flatten() {
        let src = e.path().join("src");
        if src.is_dir() {
            rs_files_under(&src, &mut files);
        }
    }
    assert!(
        !files.is_empty(),
        "scanned no sources — path logic is wrong"
    );

    let mut out = BTreeSet::new();
    for f in files {
        let Ok(text) = std::fs::read_to_string(&f) else {
            continue;
        };
        for (flag, line) in scan_source(&text) {
            if PRESENCE_ONLY_ALLOWLIST.contains(&flag.as_str()) {
                continue;
            }
            let rel = f
                .strip_prefix(root.join("crates"))
                .unwrap_or(&f)
                .to_string_lossy()
                .into_owned();
            out.insert(Violation {
                flag,
                file: rel,
                line,
            });
        }
    }
    out
}

/// RATCHET: every converted flag must stay value-aware, everywhere.
///
/// Not ignored — this is the regression test for the fix. It fails the moment any of the
/// 16 flags regresses to `.is_ok()`/`.is_some()` at ANY site, which matters because this
/// repo's dominant bug shape is "a change applied to one site, not its siblings" — and
/// the original enumeration itself had exactly that defect (it listed
/// DS4_MOE_CPU_VIA_DEQUANT but not DS4_ZERO_ROUTED_MOE, OR'd on the same line).
#[test]
fn converted_flags_stay_value_aware() {
    let found = collect_violations();
    let regressed: Vec<String> = found
        .iter()
        .filter(|v| CONVERTED_FLAGS.contains(&v.flag.as_str()))
        .map(|v| format!("{}:{}  {}", v.file, v.line, v.flag))
        .collect();
    assert!(
        regressed.is_empty(),
        "these flags were converted to the value-aware helper and have REGRESSED to \
         presence-only — `FLAG=0` now turns them ON again:\n  {}",
        regressed.join("\n  ")
    );
}

/// The converted flags must actually USE the helper — a site deleted outright would pass
/// the ratchet above vacuously (it only checks that presence-only reads are ABSENT).
#[test]
fn converted_flags_call_the_helper() {
    let mut missing = Vec::new();
    for f in CONVERTED_FLAGS {
        let mut files = Vec::new();
        let root = repo_root();
        if let Ok(rd) = std::fs::read_dir(root.join("crates")) {
            for e in rd.flatten() {
                let src = e.path().join("src");
                if src.is_dir() {
                    rs_files_under(&src, &mut files);
                }
            }
        }
        let needle = format!("flag_enabled(\"{f}\"");
        let seen = files
            .iter()
            .any(|path| std::fs::read_to_string(path).is_ok_and(|src| src.contains(&needle)));
        if !seen {
            missing.push(f.to_string());
        }
    }
    assert!(
        missing.is_empty(),
        "converted flags with no flag_enabled() call site left — deleted, renamed, or the \
         conversion was reverted:\n  {}",
        missing.join("\n  ")
    );
}

/// THE LINT — now the permanent gate. Every presence-only read of a boolean `DS4_*` flag
/// is a bug: `FLAG=0` turns the thing ON, backwards from this repo's dominant convention
/// and from every doc and script.
///
/// It went green on 2026-07-15 (101 sites -> 0) via three separate corrections, and the
/// order matters — two of them were defects in the LINT, not the code:
///
///  1. **The scanner's line numbers were wrong.** Comment lines were blanked one space per
///     CHAR, so a 3-byte character became a 1-byte space and every location after it
///     drifted (DS4_ASPLIT_DBG reported at 725, actually 728; DS4_CAP at 7450, actually
///     7466). Anyone triaging from its output read the wrong code.
///  2. **Default-seeding is not a bug** — `if var(X).is_err() { set_var(X, "8192") }` asks
///     "did the operator choose?", and presence is the RIGHT question; the real read
///     elsewhere is value-aware. 16 sites / 9 flags, incl. the whole DS4_PREFILL_CHUNK
///     family. Rewriting those to flag_enabled() would have been a REGRESSION: `FLAG=0`
///     would look unset and re-seed the default over an explicit choice.
///  3. Only then were the remaining 85 sites real. All 85 converted.
///
/// If this fails, you added a presence-only read of a boolean flag. Use
/// `flag_enabled(name, default)`. Presence-only is legitimate for exactly two things:
/// default-seeding (auto-exempted above) and "the caller made an explicit choice, whatever
/// the value" — spell the latter `var_os(..).is_some()` with a comment, and allowlist it.
#[test]
fn no_presence_only_checks_on_behavioural_flags() {
    let found = collect_violations();
    let report: Vec<String> = found
        .iter()
        .map(|v| {
            format!(
                "{}:{}  {}  — `{}=0` ENABLES it",
                v.file, v.line, v.flag, v.flag
            )
        })
        .collect();
    assert!(
        report.is_empty(),
        "{} presence-only check(s) on boolean-named DS4_* flags. Each reads backwards: \
         setting the flag to 0 turns it ON. Convert to the value-aware helper \
         (`flag_enabled(name, default)`), or, if the flag only gates stderr output, \
         add it to PRESENCE_ONLY_ALLOWLIST:\n  {}",
        report.len(),
        report.join("\n  ")
    );
}
