//! Structural lint: keep author-local and process-tracking vocabulary out of the
//! crates that ship publicly.
//!
//! `crates/ds4_engine`, `crates/ds4_metal` and `crates/ds4_server` are copied
//! verbatim into the public `ds4-rs-metal` repo by `deploy-ds4-rs-metal.toml`.
//! Anything written here is published, including comments.
//!
//! This is not hypothetical bookkeeping. A single release cut in 2026-08 would
//! have shipped: 8 files carrying home-directory model paths that resolve
//! for nobody else, the *private* repo name in two BUILD-SCRIPT CODE paths, 39
//! tracker ids, 29 references to design docs that are not published (dangling for
//! every reader), and 235 leading milestone tags. None of it was noticed by
//! review; all of it was found by grepping the payload afterwards.
//!
//! The deeper reason this needs to be mechanical rather than a convention: the
//! vocabulary is *re-introduced continuously*. Every agent-assisted change adds
//! "Phase C.3b", a milestone tag, a tracker id as a matter of habit, so a
//! one-time cleanup decays back to the starting state within weeks. A rule that
//! lives only in CLAUDE.md fails open — exactly like the `ENV_LOCK` convention
//! next door, which held only until the next test forgot it.
//!
//! ## If this test fails
//!
//! Do not delete the comment. Delete the TAG and keep the sentence:
//!
//! ```text
//! /// <milestone> <tracker-id> Phase D Slice 1 — pack the scales  [before]
//! /// Pack the per-layer scales                                  [after]
//! ```
//!
//! For a path, resolve it at runtime instead of hard-coding one:
//!
//! ```ignore
//! let model = std::env::var("DS4_GGUF").unwrap_or_else(|_| {
//!     format!("{}/models/x.gguf", std::env::var("HOME").unwrap_or_default())
//! });
//! ```
//!
//! Rationale belongs in comments; tracking identifiers do not. A reader of the
//! public repo cannot resolve a tracker id, and it tells them nothing the
//! sentence around it does not.

use std::path::{Path, PathBuf};

/// The crates copied verbatim into the public repo.
const PUBLISHED: &[&str] = &["ds4_engine", "ds4_metal", "ds4_server"];

/// Also published, and NOT a crate: the committed MSL artifacts. Scanning only
/// the crates left five `.metal` files shipping milestone tags — the same
/// too-narrow-scope defect this kind of gate exists to prevent. Relative to the
/// `crates/` parent.
const PUBLISHED_NON_CRATE: &[&str] = &["../benchmarks/ds4_msl/emitted"];

/// Classes that must stay at zero. Each is `(name, matcher, why)`.
type Rule = (&'static str, fn(&str) -> bool, &'static str);

fn has_author_path(l: &str) -> bool {
    l.contains(concat!("/Us", "ers/")) || l.contains(concat!("/ho", "me/"))
}
/// Private repo names, assembled from fragments.
///
/// Spelling them literally would put the very strings this rule forbids into a
/// file that is itself published — and would force the lint to skip itself,
/// which is a hole: a gate that cannot check its own file is one edit away from
/// being the only unchecked thing in the tree. Split, the lint scans itself.
fn has_private_repo(l: &str) -> bool {
    let low = l.to_ascii_lowercase();
    let needles = [
        concat!("ascend", "-rs"),
        concat!("ascend", "_rs"),
        concat!("macapp", "-plan"),
    ];
    needles.iter().any(|n| low.contains(n))
}
fn has_task_id(l: &str) -> bool {
    for kw in ["task #", "issue #", "Task #", "Issue #"] {
        if let Some(i) = l.find(kw) {
            if l[i + kw.len()..].starts_with(|c: char| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}
/// A milestone tag carrying a tracker number: `M<n> #<id>` forms.
///
/// The `#<digits>` is required. `M5` alone is ambiguous with an Apple GPU
/// generation — "M5 Max", "the M1 Ultra result" — and those are legitimate
/// technical content that must survive.
fn has_milestone_tag(l: &str) -> bool {
    let b = l.as_bytes();
    for (i, w) in b.windows(2).enumerate() {
        if w[0] != b'M' || !w[1].is_ascii_digit() {
            continue;
        }
        // Not preceded by an identifier char (avoid `SM4`, `foo_M4`).
        if i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_') {
            continue;
        }
        let rest = &l[i + 1..];
        let tag: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        let after = rest[tag.len()..].trim_start();
        if let Some(num) = after.strip_prefix('#') {
            if num.starts_with(|c: char| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

fn has_internal_doc(l: &str) -> bool {
    let Some(i) = l.find("docs/") else { return false };
    let rest = &l[i + 5..];
    // Only ALL-CAPS doc names are internal; the published write-ups are
    // lowercase (docs/ds4-rs-metal-apple-silicon-en.md).
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    name.len() >= 4
        && name.chars().all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
        && rest[name.len()..].starts_with(".md")
}

const RULES: &[Rule] = &[
    ("author-absolute path", has_author_path,
     "resolves for nobody else and leaks the author's directory layout"),
    ("private repo name", has_private_repo,
     "names a repository the public reader has no access to"),
    ("task/issue id", has_task_id,
     "unresolvable outside the private tracker"),
    ("milestone tag", has_milestone_tag,
     "internal milestone/tracker id; the sentence after it is the useful part"),
    ("internal doc reference", has_internal_doc,
     "points at a design doc that is NOT published — a dangling link"),
];

/// Leading milestone/phase tags. Not yet zero: 82 remain where the tag is the
/// sentence's SUBJECT ("Phase B delegates X"), which cannot be removed
/// mechanically without leaving a fragment. This is a RATCHET — the count may
/// fall, never rise. Lower it when you clean some up.
const PHASE_TAG_BUDGET: usize = 82;

fn is_leading_phase_tag(l: &str) -> bool {
    let t = l.trim_start();
    let Some(rest) = t
        .strip_prefix("///")
        .or_else(|| t.strip_prefix("//!"))
        .or_else(|| t.strip_prefix("//"))
    else {
        return false;
    };
    let r = rest.trim_start();
    let Some(after) = r.strip_prefix("Phase ") else { return false };
    after.starts_with(|c: char| c.is_ascii_uppercase() || c.is_ascii_digit())
}

fn crates_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ds4_metal has a parent")
        .to_path_buf()
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            walk(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs" || x == "metal") {
            out.push(p);
        }
    }
}

#[test]
fn published_crates_carry_no_author_or_tracking_vocabulary() {
    let root = crates_dir();
    let mut files = Vec::new();
    for c in PUBLISHED {
        walk(&root.join(c), &mut files);
    }
    for d in PUBLISHED_NON_CRATE {
        walk(&root.join(d), &mut files);
    }
    assert!(
        files.len() > 100,
        "only {} source files found under {} — the walk is not seeing the \
         published crates, so this lint would pass vacuously",
        files.len(),
        root.display()
    );

    let mut violations: Vec<String> = Vec::new();
    let mut phase_tags = 0usize;

    for f in &files {
        let Ok(src) = std::fs::read_to_string(f) else { continue };
        let rel = f.strip_prefix(&root).unwrap_or(f);
        for (n, line) in src.lines().enumerate() {
            for (name, matches, why) in RULES {
                if matches(line) {
                    violations.push(format!(
                        "{}:{}: {name} — {why}\n      {}",
                        rel.display(),
                        n + 1,
                        line.trim()
                    ));
                }
            }
            if is_leading_phase_tag(line) {
                phase_tags += 1;
            }
        }
    }

    assert!(
        violations.is_empty(),
        "{} publishable-surface violation(s). These are COPIED VERBATIM into the \
         public repo:\n\n  {}\n\nDelete the tag, keep the sentence — see this \
         file's header.",
        violations.len(),
        violations.join("\n  ")
    );

    assert!(
        phase_tags <= PHASE_TAG_BUDGET,
        "leading Phase tracking tags rose to {phase_tags}, budget is \
         {PHASE_TAG_BUDGET}. This is a ratchet: it may fall, never rise. Write \
         `/// Pack the per-layer scales`, not `/// Phase D — pack the per-layer \
         scales`. If you legitimately reduced the count, lower PHASE_TAG_BUDGET \
         to {phase_tags} in the same commit."
    );
}
