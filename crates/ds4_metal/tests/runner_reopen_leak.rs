//! Regression: `DecodeRunner` must not leak the model `MTLResidencySet` on
//! re-open. The set pins ~78 GB of mmap-backed weight buffers resident via
//! `addAllocation`; before `impl Drop for MetalState` (macos.rs) released it,
//! every open leaked a whole model's residency and the process SIGSEGV'd after
//! ~5 opens (this is what blocked the freegen_fidelity length sweep from running
//! in one process).
//!
//! This opens+warms+drops the runner N times (default 6, past the old crash
//! point). PASS = the loop completes (a leak regression SIGSEGVs / OOMs before
//! the end) AND resident memory stays bounded (a leak climbs by a model per
//! open). Gated on DS4_GGUF (needs Metal + ~78 GB warm); NOT a CI check — run
//! via scripts/ds4_lean_gate.sh on the Studio.
use ds4_metal::decode_runner::{DecodeRunner, DecodeSession};

/// Physical footprint of THIS process, in GB.
///
/// This test guards a ~78 GB `MTLResidencySet` leak. It used to measure with `ps -o rss=`,
/// which CANNOT SEE Metal / IOAccelerator / unified-memory allocations — so the assert below
/// was VACUOUS for the exact class it exists to catch, while sitting in the pre-merge gate
/// (scripts/ds4_lean_gate.sh) under a banner claiming "RSS bounded". Measured 2026-07-14 on a
/// live engine: `ps` reported **0.1 GB** while **36 GB** of Metal buffers were resident;
/// `vmmap --summary` reported the 36 GB correctly. A guard that cannot observe the thing it
/// guards is worse than no guard: it converts an unknown into a false assurance.
///
/// vmmap prints e.g. `Physical footprint:  36.4G` / `137.9M`.
fn footprint_gb() -> f64 {
    let pid = std::process::id().to_string();
    let out = match std::process::Command::new("vmmap")
        .args(["--summary", &pid])
        .output()
    {
        Ok(o) => o,
        Err(_) => return 0.0,
    };
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let l = line.trim();
        // Take the plain "Physical footprint:" line, not "(peak)".
        if l.starts_with("Physical footprint:") {
            if let Some(tok) = l.split_whitespace().last() {
                return parse_size_gb(tok);
            }
        }
    }
    0.0
}

/// "36.4G" / "137.9M" / "512K" → GB.
fn parse_size_gb(tok: &str) -> f64 {
    let (num, mult) = match tok.chars().last() {
        Some('G') => (&tok[..tok.len() - 1], 1.0),
        Some('M') => (&tok[..tok.len() - 1], 1.0 / 1024.0),
        Some('K') => (&tok[..tok.len() - 1], 1.0 / 1024.0 / 1024.0),
        Some('T') => (&tok[..tok.len() - 1], 1024.0),
        _ => (tok, 1.0 / 1024.0 / 1024.0 / 1024.0), // bare bytes
    };
    num.parse::<f64>().map(|v| v * mult).unwrap_or(0.0)
}

#[test]
fn runner_reopen_no_residency_leak() {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("SKIP: DS4_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("SKIP: DS4_GGUF not a file");
        return;
    }
    let n: usize = std::env::var("DS4_REOPEN_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    // A short prompt is enough — warm_up_expert_pages() is what pins the full
    // ~78 GB residency set that used to leak.
    let prompt: Vec<i32> = (1..=8).collect();

    let mut base = 0.0f64;
    for i in 0..n {
        {
            let runner = DecodeRunner::open(&path, 128).expect("open runner");
            let warmed = runner.dispatcher.warm_up_expert_pages();
            let mut s = DecodeSession::new(&runner);
            s.prefill(&prompt).expect("prefill");
            let _ = s.logits();
            eprintln!(
                "[reopen-leak] open {}/{}: warmed {:.1} GB",
                i + 1,
                n,
                warmed as f64 / 1e9
            );
        } // <- runner drops here; MetalState::drop MUST release the residency set

        let rss = footprint_gb();
        eprintln!("[reopen-leak]   after drop, RSS = {:.1} GB", rss);
        if i == 0 {
            base = rss;
            continue;
        }
        // With the leak, each open pins another resident model (~78 GB) that the
        // drop never frees, so RSS climbs by tens of GB per open. Bounded (with
        // the fix RSS is flat across opens) — 40 GB slack for page cache is well
        // under one leaked model.
        assert!(
            rss < base + 40.0,
            "physical footprint grew to {:.1} GB (open-1 baseline {:.1} GB) by open {} — the model \
             MTLResidencySet is leaking on re-open; MetalState::drop / detach_residency_set \
             (macos.rs) has regressed. NOTE: measured via vmmap, not ps RSS — RSS is blind to \
             Metal allocations and this assert was vacuous until 2026-07-14.",
            rss,
            base,
            i + 1
        );
    }
    eprintln!(
        "[reopen-leak] PASS: {} re-opens, no SIGSEGV, RSS bounded.",
        n
    );
}
