//! Buffer-lifetime / recycling-hazard SOURCE-LEVEL guards.
//!
//! WHY THIS FILE IS SOURCE-LEVEL AND NOT A RUNTIME TEST
//! ====================================================
//! The bug class these guard against is a RACE: a Metal buffer's backing is
//! recycled / freed / overwritten while a queued-but-uncompleted command buffer
//! still references it. It is not deterministically reproducible — the confirmed
//! instance (c5c87fe16, the batched-chunk L=3000 collapse) took days to pin, was
//! published-then-refuted three times (numerics → footprint → nondeterminism),
//! and its accepted "fix" is admitted in 2828ef186 to work by ALLOC-SHIFT, not by
//! the mechanism its own commit message claims. A `#[test]` that dispatches and
//! diffs would be green on ~4 of 5 runs and would teach us nothing.
//!
//! So instead we assert the INVARIANTS over the source text. Each check states a
//! rule the codebase must obey; violations are reported with file:line. Sites that
//! violate a rule TODAY are listed in `KNOWN_DEBT` with a reason, so the suite is
//! green now and any NEW violation fails. `known_debt_is_not_stale` forces a debt
//! entry to be DELETED once its site is fixed, so the allowlist cannot rot.
//!
//! THE THREE MECHANISMS, AND WHICH ONE IS REAL
//! ===========================================
//! Read 2828ef186 before touching this file. Established by reading + by the
//! repo's own A/B knobs:
//!
//!   1. OBJECT RETENTION — REFUTED as a hazard. Metal DOES retain an `MTLBuffer`
//!      referenced by an encoded dispatch; dropping the Rust-side `metal::Buffer`
//!      does NOT free it out from under a queued cb. `2828ef186` proved this
//!      directly (`DS4_CHUNK_CARRIER_KEEPALIVE=hold`, a pure reference-hold,
//!      DEGENERATED — "Metal was already keeping the carriers alive").
//!      => Do NOT write a test that hunts for "buffer dropped before commit".
//!
//!   2. CROSS-BUFFER PAGE ALIASING — REFUTED for the B>=4 race, at
//!      `deferred.rs:9133`: "page-isolating this slice
//!      (DS4_BATCH_PAGE_ISOLATE_ALL=1) was PROVEN not to fix the B>=4 race ...
//!      the hazard is NOT cross-buffer page aliasing".
//!      => Do NOT re-derive this story from the (stale) `slice_out_f32_page_isolated`
//!      doc-comment, which still bills itself "★ THE B>=4 BATCHED-DECODE RACE FIX".
//!      `page_isolated_slice_doc_does_not_relitigate_refuted_story` guards that.
//!
//!   3. BACKING that Metal DOES NOT OWN — the REAL residue, and what this file
//!      guards. Retention protects the MTLBuffer OBJECT; it protects neither of:
//!        (a) `new_buffer_with_bytes_no_copy` backing — caller-owned host memory.
//!            Metal never owns it, so freeing / munmapping / `malloc` pressure-
//!            relieving it while the GPU reads = read of freed memory, and Metal
//!            has no way to know.
//!        (b) a live buffer's CONTENTS — a CPU `contents()` write is not
//!            hazard-tracked against a queued GPU read of the same buffer. The
//!            codebase says this itself, twice, at `macos.rs:2507` (gpu_zero_buffer)
//!            and `macos.rs:2799` (drain_queue).
//!
//! THE CORRECT PRECEDENTS (cite these in fixes; do not invent a new mechanism)
//! ==========================================================================
//!   * `MetalState::drain_queue`            macos.rs:2810 — commit+wait a no-op cb
//!     on the serial queue before ANY CPU write into a pooled Shared buffer that a
//!     queued dispatch might still read. Used correctly by
//!     `reset_decode_state_pools` (macos.rs:2818) and `_seq` (macos.rs:2869).
//!   * `MetalState::gpu_zero_buffer`        macos.rs:2521 — replace a CPU
//!     `write_bytes` with a blit `fill_buffer` on the same queue (hazard-tracked).
//!     Scope twin: `BatchScope::gpu_zero_fill` / `zero_fill_safe` deferred.rs:5361.
//!   * `DecodeRunner._views_keepalive`      decode_runner.rs:44 — the mmap backing
//!     every no-copy expert buffer, declared AFTER `dispatcher` so it outlives it.
//!   * `run_mtp_chain_drafts` prev_hc clone mtp_bundle.rs:401 — clone the
//!     `metal::Buffer` out of the scope so it outlives the scope.
//!   * `CAP` thread_local                   deferred.rs:653 — "Buffers are owned
//!     here so they outlive the scope"; drained only after the terminal wait.
//!   * `ChunkResync`                        single_buffer_encoder.rs:3622 — clone
//!     the pool/ring buffers, read them past the terminal wait.
//!
//! DO NOT run these against a GPU. This file opens no device and dispatches
//! nothing; it is pure text analysis and is safe to run while a GPU measurement
//! is in flight.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Known debt. Each entry = a site that violates a rule below TODAY.
// An entry MUST be deleted when its site is fixed (`known_debt_is_not_stale`
// fails otherwise). Do not add an entry to silence a NEW violation — fix it.
// ---------------------------------------------------------------------------
const KNOWN_DEBT: &[(&str, &str)] = &[
    (
        "drop-order/DecodeRunner::composed",
        "decode_runner.rs: `composed` (owns the f32 weight Vecs that \
         cached_weight_buffer wraps no-copy) is declared BEFORE `dispatcher` \
         (owns weight_buf_cache holding those buffers), so it drops FIRST. \
         The sibling field `_views_keepalive` gets this right and says why. \
         FIX: move `composed` below `dispatcher`.",
    ),
    (
        "no-copy-cache/free_dead_f32_weights",
        "decode_runner.rs::free_dead_f32_weights frees the f32 weight Vecs and \
         then malloc_zone_pressure_relief()s the pages, but never purges \
         MetalState::weight_buf_cache, which is keyed by (host_ptr, byte_len) \
         and may hold a no_copy MTLBuffer over exactly those pages. \
         FIX: purge the cache entries for each freed slice BEFORE freeing.",
    ),
    (
        "cpu-write-vs-queued-read/chunk_layer compressor pool warm-up",
        "single_buffer_encoder.rs ~3560: write_bytes() zeroes the POOLED \
         mpk/mps/ipk/ips (compressor_state_kv_or_alloc &c) with no drain, \
         inside chunk_layer, where event_split() has already pushed \
         committed-but-uncompleted cbs into pending_cbs. \
         reset_decode_state_pools zeroes the SAME pools and drain_queue()s first. \
         FIX: scope.drain_all_stage(..) or MetalState::gpu_zero_buffer.",
    ),
    (
        "cpu-write-vs-queued-read/moe_routed_step_encode scratch",
        "macos.rs ~5104: the pooled MoeScratch x_buf/ids_buf/weights_buf are \
         CPU-written on the justification (macos.rs:5100) that 'the prior \
         wait_until_completed on the previous call's command buffer' has run — \
         true only on the legacy external_cb=None path. On external_cb=Some the \
         function explicitly does NOT commit or wait (macos.rs:4850). The \
         adjacent note (macos.rs:4856) reasons purely from Arc RETENTION, which \
         is the mechanism 2828ef186 refuted: retention keeps the buffer alive, \
         it does not stop a CPU write from stomping its contents. \
         Mitigated today because the encoder path passes external_x_buf/router_bufs \
         = Some, so both copies are skipped. FIX: drain_queue() when external_cb \
         is Some and either copy would run, or assert both are Some on that path.",
    ),
    (
        "doc-vs-reality/new_output_buffer zero-fill safety claim",
        "macos.rs:11458 claims a CPU write to a brand-new alloc is safe because \
         'the recycle-stomp hazard gpu_zero_buffer documents applies only to \
         RE-handed-out pool buffers'. deferred.rs:5350 (gpu_zero_fill) asserts the \
         exact opposite as THE hazard it fixes: 'a CPU pointer write to a FRESH \
         buffer is NOT hazard-tracked ... the Metal heap can recycle a FRESH \
         buffer's backing from a buffer still referenced by a queued dispatch'. \
         Both cannot be true. Under mechanism (1) (retention is real) the \
         deferred.rs claim is the wrong one and its DS4_BATCH_GPU_ZERO_FILL A/B \
         result has some other explanation. FIX: settle it and correct the loser; \
         a contradiction of this shape is exactly what burned days here.",
    ),
    (
        "doc-vs-reality/slice_out_f32_page_isolated",
        "deferred.rs:5419 bills slice_out_f32_page_isolated '★ THE B>=4 \
         BATCHED-DECODE RACE FIX' and implies it is the default ('DS4_BATCH_SLICE_\
         SHARE_PAGE=1 reverts to the packed slice_out_f32'). It is NOT: no \
         production call site calls it; it is reachable only via the diagnostic \
         DS4_BATCH_PAGE_ISOLATE_ALL=1, and deferred.rs:9133 records that page \
         isolation was PROVEN not to fix the race. The doc is a landmine for the \
         next reader. FIX: rewrite the doc to lead with the refutation.",
    ),
];

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn read(name: &str) -> String {
    let p = src_dir().join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// Every `.rs` under `src/`, as (file_name, contents).
fn all_src() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack = vec![src_dir()];
    while let Some(d) = stack.pop() {
        let rd = match std::fs::read_dir(&d) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                let rel = p
                    .strip_prefix(src_dir())
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .into_owned();
                if let Ok(s) = std::fs::read_to_string(&p) {
                    out.push((rel, s));
                }
            }
        }
    }
    out.sort();
    out
}

/// Collector: a check pushes `(debt_id, "file:line — detail")`.
#[derive(Default)]
struct Violations(Vec<(String, String)>);

impl Violations {
    fn push(&mut self, id: &str, detail: String) {
        self.0.push((id.to_string(), detail));
    }

    /// Fail on any violation whose id is NOT in `KNOWN_DEBT`; print the rest.
    fn assert_only_known_debt(self, rule: &str) {
        let known: BTreeSet<&str> = KNOWN_DEBT.iter().map(|(k, _)| *k).collect();
        let mut fresh = Vec::new();
        for (id, detail) in &self.0 {
            if known.contains(id.as_str()) {
                eprintln!("[known-debt] {id}: {detail}");
            } else {
                fresh.push(format!("  {id}: {detail}"));
            }
        }
        assert!(
            fresh.is_empty(),
            "\n\nRULE VIOLATED: {rule}\n\n{}\n\n\
             This is the buffer-recycling hazard class (see the module doc of \
             tests/buffer_lifetime_hazards.rs and commit 2828ef186). Fix the site \
             using one of the cited precedents — do NOT add it to KNOWN_DEBT.\n",
            fresh.join("\n"),
        );
    }

    fn ids(&self) -> BTreeSet<String> {
        self.0.iter().map(|(k, _)| k.clone()).collect()
    }
}

fn line_of(hay: &str, byte_idx: usize) -> usize {
    hay[..byte_idx].matches('\n').count() + 1
}

/// Doc-comment prose wraps across `///` lines, so a phrase we want to match is
/// usually split. Strip comment markers and collapse whitespace so a phrase can
/// be searched as one string.
fn flatten_prose(s: &str) -> String {
    s.replace("///", " ")
        .replace("//", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Line of the first occurrence of `phrase` in the FLATTENED prose of `body`,
/// found by locating the phrase's first few words in the raw text.
fn line_of_phrase(body: &str, first_words: &str) -> usize {
    body.find(first_words)
        .map(|i| line_of(body, i))
        .unwrap_or(0)
}

// ===========================================================================
/// End of the region to scan: the close of the enclosing `fn`, found by brace
/// matching from the anchor, falling back to `min_window` chars.
///
/// The previous fixed-char windows drifted as the functions grew. Two live hazards
/// slipped past: `self.moe_scratch.lock()` moved to +10585 (window 9000), so the site
/// read as "no longer pooled"; and the compressor's `contents()` moved to +1075
/// (window 700), so `known_debt_is_not_stale` reported a hazard that is STILL THERE as
/// FIXED. Reporting a live hazard as fixed is the worst outcome a gate can have, so
/// scope to the syntax instead of a byte count.
fn scan_end(body: &str, at: usize, min_window: usize) -> usize {
    let bytes = body.as_bytes();
    // Find the first `{` at or after the anchor, then match it.
    let Some(open_rel) = body[at..].find('{') else {
        return (at + min_window).min(body.len());
    };
    let open = at + open_rel;
    let mut depth = 0i32;
    for i in open..bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    // Never scan LESS than the declared minimum: an anchor that is a
                    // bare comment (the compressor site) closes its first block early.
                    return (i + 1).max((at + min_window).min(body.len()));
                }
            }
            _ => {}
        }
    }
    body.len()
}

/// True when a drain/wait appears BEFORE the first CPU `contents()` write in `w`.
///
/// Order matters: `moe_routed_step_encode` ends with a `wait_until_completed` that is both
/// AFTER its CPU writes and conditional on `external_cb.is_none()`. Scanning the whole
/// function without regard to position counted that as a guard and reported a live hazard
/// as fixed -- the failure mode this file's own module doc warns about.
fn guarded_before_write(w: &str, guards: &[&str]) -> bool {
    let Some(write_at) = w.find("contents()") else {
        return true; // no CPU write => nothing to guard
    };
    guards
        .iter()
        .filter_map(|g| w.find(g))
        .any(|g_at| g_at < write_at)
}

/// Name of the `fn` enclosing byte offset `idx`, or empty at file scope.
fn enclosing_fn(body: &str, idx: usize) -> String {
    let mut best = String::new();
    for (f, _) in body[..idx].match_indices("fn ") {
        let rest = &body[f + 3..idx];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() {
            continue;
        }
        match rest[name.len()..].chars().next() {
            Some('(') | Some('<') => best = name,
            _ => {}
        }
    }
    best
}

// RULE 1 — every `new_buffer_with_bytes_no_copy` site declares who owns the
//          backing and why that owner outlives the buffer.
//
// This is hazard mechanism (3a): Metal does not own, and cannot retain, the
// host memory behind a no-copy buffer. A new site added without a written
// backing-lifetime argument is the single highest-value thing to catch, because
// the failure is silent (freed pages read back as zeros after
// malloc_zone_pressure_relief, not as a crash).
// ===========================================================================

/// The three production no-copy sites, each with the owner of its backing as
/// established by reading. A 4th site must be added here *with* its argument.
const NO_COPY_SITES: &[(&str, &str, &str)] = &[
    (
        "macos.rs",
        "cached_weight_buffer",
        "backing = caller's &[f32], contractually a lifetime-stable borrow from \
         ComposedModelWeights (contract written at macos.rs:3126). Owner = \
         DecodeRunner::composed. SEE KNOWN_DEBT drop-order/DecodeRunner::composed \
         and no-copy-cache/free_dead_f32_weights — both weaken this owner.",
    ),
    (
        "macos.rs",
        "cached_q8_0_raw_buffer",
        "backing = &[u8] q8 bytes, normally Cow::Borrowed into the model mmap \
         (owner = DecodeRunner::_views_keepalive, declared last => outlives \
         dispatcher). Owned-Vec variants live in ComposedModelWeights and are \
         never freed by free_dead_f32_weights (it frees f32 only).",
    ),
    (
        "quantized_experts.rs",
        "load_quant_tensor",
        "backing = the LayerViews mmap slice; SAFETY note at \
         quantized_experts.rs:909 names DecodeRunner as the holder. Verified: \
         DecodeRunner::_views_keepalive is the LAST field (decode_runner.rs:44) \
         so it drops AFTER dispatcher. CORRECT.",
    ),
];

#[test]
fn no_copy_sites_are_enumerated_with_a_backing_owner() {
    // Name of the nearest `fn <name>(` / `fn <name><` declared before `idx`.
    // Requiring the `(`/`<` keeps prose like "…fn returns…" out of the result.

    let mut v = Violations::default();
    for (file, body) in all_src() {
        for (idx, _) in body.match_indices("new_buffer_with_bytes_no_copy") {
            let line = line_of(&body, idx);
            // Skip mentions in COMMENTS: the name appears in doc comments describing the
            // pattern (e.g. lib.rs:106, "/// One `new_buffer_with_bytes_no_copy` per
            // (layer, gate|up|down)"), which is prose, not a call. The sibling
            // `glm_moe_slots_load` scan already skips doc-comment mentions the same way;
            // this one did not, and flagged that line as an undocumented no-copy site.
            let line_start = body[..idx].rfind('\n').map_or(0, |n| n + 1);
            let prefix = body[line_start..idx].trim_start();
            if prefix.starts_with("//") || prefix.starts_with("*") {
                continue;
            }
            let f = enclosing_fn(&body, idx);
            // `try_wrap_no_copy` (lib.rs:1144) is a pure probe: it wraps, reads
            // `.length()`, and drops the buffer without ever encoding it into a
            // cb. No GPU can touch the backing => not a hazard.
            if f == "try_wrap_no_copy" {
                continue;
            }
            let known = NO_COPY_SITES
                .iter()
                .any(|(sf, sfn, _)| file.ends_with(sf) && f == *sfn);
            if !known {
                v.push(
                    "no-copy/undocumented-site",
                    format!(
                        "{file}:{line} (fn {f}) — new_buffer_with_bytes_no_copy at a site \
                         not listed in NO_COPY_SITES. The backing is CALLER-owned; Metal \
                         retains the MTLBuffer OBJECT but NOT this memory (2828ef186), so \
                         a queued cb will happily read it after the owner frees, moves, or \
                         remaps it. State the owner and why it outlives every buffer handed \
                         out, then add it to NO_COPY_SITES."
                    ),
                );
            }
        }
    }
    v.assert_only_known_debt("every no-copy site must name the owner of its backing");
}

#[test]
fn no_copy_sites_carry_a_lifetime_contract_comment() {
    // The contract must be legible AT the site, not only in this test.
    for (file, fname, _) in NO_COPY_SITES {
        let body = read(file);
        let at = body
            .find(&format!("fn {fname}"))
            .unwrap_or_else(|| panic!("{file}: fn {fname} not found — NO_COPY_SITES is stale"));
        // Look at the doc block / body around the fn for an explicit lifetime word.
        let lo = body[..at].rfind("\n\n").unwrap_or(0);
        let hi = (at + 6000).min(body.len());
        let window = &body[lo..hi];
        assert!(
            window.contains("outlive") || window.contains("SAFETY") || window.contains("lifetime"),
            "{file}::{fname} wraps caller-owned memory no-copy but its doc/body \
             states no backing-lifetime argument. Metal does NOT retain the \
             backing (only the MTLBuffer object — see 2828ef186). Write the \
             argument: who owns it, and why does it outlive every handed-out buffer?"
        );
    }
}

// ===========================================================================
// RULE 2 — a struct that owns BOTH a no-copy backing and the cache/state that
//          holds buffers over it must declare the backing LAST (Rust drops
//          fields in declaration order).
// ===========================================================================

#[test]
fn decode_runner_declares_backings_after_the_dispatcher() {
    let body = read("decode_runner.rs");
    let at = body
        .find("pub struct DecodeRunner {")
        .expect("DecodeRunner struct not found");
    let end = body[at..].find("\n}").expect("struct end") + at;
    let decl = &body[at..end];

    let pos = |needle: &str| decl.find(needle);
    let dispatcher = pos("pub dispatcher:").expect("dispatcher field");

    let mut v = Violations::default();

    // The mmap backing every no-copy expert buffer. Must outlive `dispatcher`.
    let views = pos("_views_keepalive:").expect("_views_keepalive field");
    if views < dispatcher {
        v.push(
            "drop-order/DecodeRunner::_views_keepalive",
            "decode_runner.rs — `_views_keepalive` (the GGUF mmap backing every \
             no-copy expert buffer, quantized_experts.rs:931) is declared BEFORE \
             `dispatcher`, so it unmaps first and the dispatcher's buffers point \
             at unmapped pages. Move it below `dispatcher`."
                .to_string(),
        );
    }

    // The f32/q8 weight Vecs that `cached_weight_buffer` wraps no-copy. Same rule.
    let composed = pos("pub composed:").expect("composed field");
    if composed < dispatcher {
        v.push(
            "drop-order/DecodeRunner::composed",
            "decode_runner.rs — `composed: ComposedModelWeights` owns the f32/q8 \
             weight Vecs that MetalState::cached_weight_buffer (macos.rs:3167) and \
             cached_q8_0_raw_buffer (macos.rs:3500) wrap NO-COPY, but it is \
             declared BEFORE `dispatcher`, which owns weight_buf_cache / \
             q8_weight_buf_cache holding those very buffers. Fields drop in \
             declaration order => the backing frees while the buffers are still \
             alive. The sibling `_views_keepalive` (decode_runner.rs:41-44) gets \
             this exactly right and documents why. Move `composed` below \
             `dispatcher`."
                .to_string(),
        );
    }

    v.assert_only_known_debt(
        "a no-copy backing must be declared after everything holding buffers over it",
    );
}

// ===========================================================================
// RULE 3 — freeing a no-copy backing must first purge the (ptr,len)-keyed cache
//          that may hold buffers over it.
//
// Why this is worse than a plain dangle: `weight_buf_cache` is keyed by
// `(host_ptr, byte_len)` (macos.rs:3149) and is never invalidated. After
// `free_dead_f32_weights` frees ~25 GB of Vecs, a LATER allocation of the same
// size can land on a freed address => `cached_weight_buffer` returns the STALE
// no-copy buffer => the GPU reads (and MoE-style kernels could write) another
// live allocation. Classic ABA. Silent wrong weights, not a crash.
// ===========================================================================

#[test]
fn freeing_no_copy_backing_purges_the_weight_buffer_cache() {
    let body = read("decode_runner.rs");
    let at = body
        .find("pub fn free_dead_f32_weights")
        .expect("free_dead_f32_weights not found");
    let end = body[at..]
        .find("\n    /// Look up the f32 embedding row")
        .map(|e| e + at)
        .unwrap_or(body.len());
    let f = &body[at..end];

    let mut v = Violations::default();
    let purges = f.contains("weight_buf_cache")
        || f.contains("purge_weight_cache")
        || f.contains("forget_weight_buffer");
    if !purges {
        v.push(
            "no-copy-cache/free_dead_f32_weights",
            format!(
                "decode_runner.rs:{} — free_dead_f32_weights frees the f32 weight \
                 Vecs (and malloc_zone_pressure_relief()s the pages) without purging \
                 MetalState::weight_buf_cache / q8_weight_buf_cache, which are keyed \
                 by (host_ptr, byte_len) and may hold no-copy MTLBuffers over exactly \
                 those pages. Safety today rests only on the hand-written claim at \
                 decode_runner.rs:230-234 that these slices never reach \
                 cached_weight_buffer on the encoder path — nothing enforces it, and \
                 the q8-vs-f32 branch is re-read from env on EVERY encoder call \
                 (DS4_Q8_PROJ, single_buffer_encoder.rs:1474/1560) while the free \
                 reads it ONCE at startup (decode_runner.rs:250, called from \
                 ds4_server/src/lib.rs:148).",
                line_of(&body, at)
            ),
        );
    }
    v.assert_only_known_debt("freeing a no-copy backing must purge the ptr-keyed buffer cache");
}

#[test]
fn free_dead_f32_weights_keeps_its_dangle_free_argument() {
    // The whole safety story is a comment. If someone deletes or waters it down
    // while the code still frees, the next reader has nothing. Pin it.
    let body = read("decode_runner.rs");
    let at = body
        .find("pub fn free_dead_f32_weights")
        .expect("free_dead_f32_weights not found");
    let doc_start = body[..at].rfind("/// All the heavy state").unwrap_or(0);
    let doc = &body[doc_start..at];
    assert!(
        doc.contains("cached_weight_buffer"),
        "free_dead_f32_weights frees memory that cached_weight_buffer may have \
         wrapped no-copy, but its doc no longer argues why that is dangle-free. \
         Restore the argument (it was at decode_runner.rs:230-234) or stop freeing."
    );
}

// ===========================================================================
// RULE 4 — a CPU write into a POOLED (re-handed-out, long-lived) Shared buffer
//          must be preceded by a drain, or be a GPU blit instead.
//
// Mechanism (3b). The codebase states the rule itself at macos.rs:2799-2809
// (drain_queue) and macos.rs:2507-2517 (gpu_zero_buffer), and obeys it in
// reset_decode_state_pools{,_seq}. These checks pin the compliant sites so the
// precedent cannot silently regress, and flag the non-compliant ones.
// ===========================================================================

#[test]
fn pool_reset_paths_still_drain_before_cpu_writes() {
    // NEGATIVE RESULT, PINNED: both reset paths are CORRECT today. They are the
    // reference implementation of the rule; if a "perf win" deletes the drain,
    // the L=3000-class collapse comes back and nothing else will catch it.
    let body = read("macos.rs");
    for f in [
        "pub(crate) fn reset_decode_state_pools(",
        "pub(crate) fn reset_decode_state_pools_seq(",
    ] {
        let at = body.find(f).unwrap_or_else(|| panic!("{f} not found"));
        let head = &body[at..(at + 2000).min(body.len())];
        let drain = head.find("self.drain_queue()").unwrap_or_else(|| {
            panic!(
                "{f} CPU-writes pooled Shared buffers (contents() write_bytes / *p=v) \
                 but no longer calls self.drain_queue() first. That drain is the ONLY \
                 thing ordering those writes against a still-in-flight prior-step cb \
                 (macos.rs:2799). Restore it."
            )
        });
        let first_write = head
            .find("contents()")
            .expect("reset path no longer writes contents() — update this test");
        assert!(
            drain < first_write,
            "{f}: drain_queue() must come BEFORE the first contents() write."
        );
    }
}

#[test]
fn cpu_writes_into_pooled_buffers_are_drained_or_blitted() {
    // Curated site list: (file, anchor, pool-accessor that proves it is POOLED,
    // debt-id). Anchors are the enclosing fn; we search a window after it.
    struct Site {
        file: &'static str,
        anchor: &'static str,
        window: usize,
        pool_marker: &'static str,
        id: &'static str,
        detail: &'static str,
    }
    let sites = [
        Site {
            file: "single_buffer_encoder.rs",
            anchor: "// Pool warm-up for decode continuation: zero the pools",
            window: 700,
            pool_marker: "compressor_state_kv_or_alloc",
            id: "cpu-write-vs-queued-read/chunk_layer compressor pool warm-up",
            detail: "the mpk/mps/ipk/ips write_bytes zeroes buffers handed out by the \
                 per-layer compressor/indexer pools while event_split() \
                 (deferred.rs:816) has already committed cbs into pending_cbs that \
                 are NOT waited. Same pools, same write, that reset_decode_state_pools \
                 drain_queue()s for.",
        },
        Site {
            file: "macos.rs",
            anchor: "pub(crate) fn moe_routed_step_encode(",
            window: 9000,
            pool_marker: "self.moe_scratch.lock()",
            id: "cpu-write-vs-queued-read/moe_routed_step_encode scratch",
            detail: "pooled MoeScratch x_buf/ids_buf/weights_buf are CPU-written on the \
                 stated basis (macos.rs:5100) that the previous call already \
                 wait_until_completed()'d — which the external_cb=Some path \
                 explicitly does not do (macos.rs:4850).",
        },
    ];

    let mut v = Violations::default();
    for s in &sites {
        let body = read(s.file);
        let at = body.find(s.anchor).unwrap_or_else(|| {
            panic!(
                "{}: anchor {:?} not found — test is stale",
                s.file, s.anchor
            )
        });
        let hi = scan_end(&body, at, s.window);
        let w = &body[at..hi];
        if !w.contains("contents()") {
            continue; // fixed, or moved — `known_debt_is_not_stale` will notice.
        }
        assert!(
            w.contains(s.pool_marker) || body[..at].contains(s.pool_marker),
            "{}: {:?} no longer shows the pool accessor {:?} — re-verify the site is \
             still pooled before trusting this check",
            s.file,
            s.anchor,
            s.pool_marker
        );
        let guarded = guarded_before_write(
            w,
            &[
                "drain_queue()",
                "drain_all_stage",
                "wait_until_completed",
                "gpu_zero_buffer",
                "zero_fill_safe",
                "gpu_zero_fill",
            ],
        );
        if !guarded {
            v.push(
                s.id,
                format!("{}:{} — {}", s.file, line_of(&body, at), s.detail),
            );
        }
    }
    v.assert_only_known_debt(
        "a CPU write into a pooled Shared buffer must drain the queue first \
         (macos.rs:2810) or be a GPU blit (macos.rs:2521)",
    );
}

#[test]
fn glm_moe_slot_lru_write_stays_behind_a_synchronous_caller() {
    // NEGATIVE RESULT, CONDITIONAL. macos.rs::glm_moe_slots_load CPU-writes the
    // LRU victim's slot straight into the long-lived, per-layer c.gate/up/down
    // pool and then hands those same buffers to the caller to bind. There is NO
    // drain in the function. It is safe ONLY because its single caller
    // (glm5_stream_metal.rs:1209, behind DS4_MOE_SLOTS) is fully synchronous —
    // glm_pair_swiglu_iq1_s_buf / glm_down_sum_iq3_xxs_buf each commit+wait. The
    // moment a second caller appears on the deferred/BatchScope path, the evicted
    // slot is overwritten under a queued read = wrong expert weights, silently.
    let body = read("macos.rs");
    assert!(
        body.contains("pub(crate) fn glm_moe_slots_load"),
        "glm_moe_slots_load moved — re-verify its caller set"
    );
    // Real call sites only: `<recv>.glm_moe_slots_load(`. Skips the definition
    // (macos.rs), the thin re-export (lib.rs), and doc-comment mentions (e.g.
    // glm5_stream_metal.rs:1441, which only names it in prose).
    let mut callers = Vec::new();
    for (file, b) in all_src() {
        if file.ends_with("macos.rs") || file.ends_with("lib.rs") {
            continue;
        }
        for (idx, _) in b.match_indices(".glm_moe_slots_load(") {
            let line_start = b[..idx].rfind('\n').map(|i| i + 1).unwrap_or(0);
            if b[line_start..idx].trim_start().starts_with("//") {
                continue; // commented-out / prose mention
            }
            // Key on the ENCLOSING FN, not file:line. What this negative result depends on
            // is WHICH function calls in (it must be the synchronous, commit+wait one) --
            // never the line it sits on. Pinning the line meant any edit above the call
            // failed the gate: it was bumped 1198 -> 1209 for an unrelated insertion, then
            // 1209 -> 1340 by a whole-repo rustfmt run, neither of which touched the
            // caller. A fn name changes only when the caller genuinely changes.
            callers.push(format!("{file}::{}", enclosing_fn(&b, idx)));
        }
    }
    assert_eq!(
        callers,
        // The ONE tolerated caller: moe_decode_fused (behind DS4_MOE_SLOTS), verified
        // synchronous -- it takes `d: &MetalDispatcher`, NOT a BatchScope, and both
        // dispatches it feeds (glm_pair_swiglu_iq1_s_buf, glm_down_sum_iq3_xxs_buf) go
        // through commit_wait_traced. That per-dispatch commit+wait is exactly what this
        // negative result is conditional on.
        vec!["glm5_stream_metal.rs::moe_decode_fused".to_string()],
        "\n\nglm_moe_slots_load (macos.rs:3231) gained/lost a caller: {callers:?}\n\n\
         Its LRU eviction CPU-writes the victim slot into the LONG-LIVED per-layer \
         c.gate/up/down buffers (macos.rs:3277-3279) with NO drain, then returns \
         those buffers for the caller to bind. That is only safe under a caller \
         that commits+waits each dispatch (the one known caller does). A caller on \
         the BatchScope/deferred path — where cbs are committed but not waited \
         (deferred.rs:816 event_split, pending_cbs) — makes it a live \
         CPU-write-vs-queued-GPU-read on the evicted slot.\n\n\
         If you added a caller: add drain_queue() (macos.rs:2810) to \
         glm_moe_slots_load's miss branch, or move the slot fill to a blit.\n"
    );
}

#[test]
fn hot_slab_fill_writes_only_fresh_buffers() {
    // NEGATIVE RESULT, PINNED. glm_moe_hot_slab_build_layer CPU-fills gate/up/down
    // (macos.rs:3380-3396) with no drain — CORRECT, because they are allocated
    // three lines above (macos.rs:3374-3376) and nothing has bound them yet. This
    // is the one CPU-write shape that is unambiguously safe. Pin it so a future
    // refactor that reuses a pooled slab here gets caught.
    let body = read("macos.rs");
    let at = body
        .find("fn glm_moe_hot_slab_build_layer")
        .expect("glm_moe_hot_slab_build_layer not found");
    let hi = (at + 2000).min(body.len());
    let w = &body[at..hi];
    let alloc = w.find("let gate = mk(gbpe);").expect(
        "hot slab no longer allocates gate locally — it may now be POOLED; \
                 if so its CPU fill needs a drain (macos.rs:2810)",
    );
    let write = w.find("contents()").expect("hot slab no longer CPU-fills");
    assert!(
        alloc < write,
        "glm_moe_hot_slab_build_layer must allocate the slab buffers before filling \
         them; a fill into a buffer obtained from elsewhere is a pooled write."
    );
}

// ===========================================================================
// RULE 5 — do not relitigate a refuted mechanism. Doc-comments that assert a
//          refuted story cost days here; they are treated as defects.
// ===========================================================================

#[test]
fn page_isolated_slice_doc_does_not_relitigate_refuted_story() {
    let body = read("deferred.rs");
    let at = body
        .find("pub fn slice_out_f32_page_isolated")
        .expect("slice_out_f32_page_isolated not found");
    let doc_lo = body[..at]
        .rfind("    /// Like [`Self::slice_out_f32`]")
        .unwrap_or(0);
    let doc = &body[doc_lo..at];

    // Is it reachable outside the diagnostic env-var?
    let real_callers: Vec<String> = all_src()
        .into_iter()
        .flat_map(|(file, b)| {
            b.match_indices("slice_out_f32_page_isolated")
                .map(|(i, _)| format!("{file}:{}", line_of(&b, i)))
                .collect::<Vec<_>>()
        })
        .filter(|s| !s.starts_with("deferred.rs:"))
        .collect();

    let mut v = Violations::default();
    let claims_the_fix = doc.contains("THE B>=4 BATCHED-DECODE RACE FIX");
    let carries_refutation = doc.contains("REFUTED") || doc.contains("PROVEN not to fix");
    if claims_the_fix && !carries_refutation && real_callers.is_empty() {
        v.push(
            "doc-vs-reality/slice_out_f32_page_isolated",
            format!(
                "deferred.rs:{} — doc bills this '★ THE B>=4 BATCHED-DECODE RACE FIX' \
                 and reads as though it were the default, but it has no production \
                 caller (reachable only via DS4_BATCH_PAGE_ISOLATE_ALL=1, \
                 deferred.rs:5398) and deferred.rs:9133 records that page-isolating \
                 the very slice this doc describes was PROVEN not to fix the race. \
                 Lead the doc with the refutation.",
                line_of(&body, at)
            ),
        );
    }
    v.assert_only_known_debt("a doc must not assert a mechanism the repo has refuted");
}

#[test]
fn the_page_aliasing_refutation_is_recorded_at_the_slice_site() {
    // The refutation lives at ONE line. If it is deleted, the next investigator
    // reads the ★ doc and re-derives the dead story. Pin the refutation itself.
    let body = read("deferred.rs");
    assert!(
        body.contains("PROVEN not to fix the B>=4 race"),
        "deferred.rs lost the record that page-isolation was PROVEN not to fix the \
         B>=4 race (was at deferred.rs:9133). That refutation is load-bearing: \
         slice_out_f32_page_isolated's doc still claims the opposite. Restore it."
    );
}

#[test]
fn the_retention_refutation_is_recorded_in_the_keepalive_fix() {
    // 2828ef186: reference-HOLD was refuted; Metal already retains the object.
    // The default-on "carrier keep-alive" in chunk_layer therefore works by
    // alloc-shift, not by keeping anything alive. Its comment currently says the
    // opposite ("keeps the backing alive past the consumer"). Anyone tuning that
    // copy for perf needs the refutation in front of them.
    let body = read("single_buffer_encoder.rs");
    let at = body.find("DS4_CHUNK_CARRIER_KEEPALIVE");
    let Some(at) = at else {
        return; // fix removed entirely; nothing to pin.
    };
    let lo = at.saturating_sub(2500);
    let w = &body[lo..(at + 500).min(body.len())];
    assert!(
        w.contains("keeps the backing alive") || w.contains("hazard-track"),
        "the DS4_CHUNK_CARRIER_KEEPALIVE comment changed shape — re-read \
         2828ef186 before trusting whatever it says now."
    );
    eprintln!(
        "[note] single_buffer_encoder.rs:{} — the DS4_CHUNK_CARRIER_KEEPALIVE \
         comment explains the fix as 'keeps the backing alive past the consumer'. \
         2828ef186 REFUTED that: a pure reference-hold DEGENERATED, so Metal was \
         already retaining the carriers and the copy works by its ALLOC-SHIFT. The \
         real racing buffer is still unidentified. Do not lean on this comment.",
        line_of(&body, at)
    );
}

// ===========================================================================
// RULE 6 — contradictory safety claims about the same mechanism are defects.
// ===========================================================================

/// True while BOTH of these live safety arguments are present:
///   * macos.rs `new_output_buffer`: a CPU zero of a FRESH alloc is SAFE, because
///     the recycle-stomp hazard "applies only to RE-handed-out pool buffers with
///     queued readers — not a brand-new alloc that nothing has bound".
///   * deferred.rs `gpu_zero_fill`: THE hazard it fixes IS "a CPU pointer write
///     to a fresh buffer", whose backing "the Metal heap can recycle ... from a
///     buffer still referenced by a queued dispatch".
/// Both phrases wrap across `///` lines, so match on flattened prose.
fn fresh_write_claims_contradict(macos: &str, deferred: &str) -> bool {
    let m = flatten_prose(macos);
    let d = flatten_prose(deferred);
    m.contains("not a brand-new alloc that nothing has bound")
        && d.contains("a CPU pointer write to a fresh buffer is NOT hazard-tracked")
}

#[test]
fn fresh_alloc_cpu_write_safety_claim_is_not_self_contradictory() {
    let macos = read("macos.rs");
    let deferred = read("deferred.rs");

    let mut v = Violations::default();
    if fresh_write_claims_contradict(&macos, &deferred) {
        v.push(
            "doc-vs-reality/new_output_buffer zero-fill safety claim",
            format!(
                "macos.rs:{} says a CPU zero of a FRESH allocation is safe because the \
                 recycle-stomp hazard 'applies only to RE-handed-out pool buffers'; \
                 deferred.rs:{} says the hazard IS exactly 'a CPU pointer write to a \
                 fresh buffer' whose backing the heap recycled from a buffer a queued \
                 dispatch still references. Both are load-bearing safety arguments for \
                 live code (new_output_buffer's zero-fill vs gpu_zero_fill). They \
                 cannot both be right. Settle it and delete the loser.",
                line_of_phrase(&macos, "only to RE-handed-out pool buffers"),
                line_of_phrase(&deferred, "THE HAZARD this fixes"),
            ),
        );
    }
    v.assert_only_known_debt("two live safety arguments must not contradict each other");
}

// ===========================================================================
// Meta: the allowlist cannot rot.
// ===========================================================================

#[test]
fn known_debt_is_not_stale() {
    // Re-run every check's detection logic and collect the ids that still fire.
    // Any KNOWN_DEBT entry that no longer fires has been FIXED => delete it, so
    // the next real occurrence is not silently swallowed by a stale allowlist.
    let mut still_firing: BTreeSet<String> = BTreeSet::new();

    // drop-order/DecodeRunner::composed
    {
        let body = read("decode_runner.rs");
        let at = body.find("pub struct DecodeRunner {").unwrap();
        let end = body[at..].find("\n}").unwrap() + at;
        let decl = &body[at..end];
        if decl.find("pub composed:") < decl.find("pub dispatcher:") {
            still_firing.insert("drop-order/DecodeRunner::composed".into());
        }
        if decl.find("_views_keepalive:") < decl.find("pub dispatcher:") {
            still_firing.insert("drop-order/DecodeRunner::_views_keepalive".into());
        }
    }
    // no-copy-cache/free_dead_f32_weights
    {
        let body = read("decode_runner.rs");
        let at = body.find("pub fn free_dead_f32_weights").unwrap();
        let f = &body[at..(at + 4000).min(body.len())];
        if !f.contains("weight_buf_cache") {
            still_firing.insert("no-copy-cache/free_dead_f32_weights".into());
        }
    }
    // cpu-write-vs-queued-read/chunk_layer compressor pool warm-up
    {
        let body = read("single_buffer_encoder.rs");
        if let Some(at) = body.find("// Pool warm-up for decode continuation: zero the pools") {
            let w = &body[at..scan_end(&body, at, 700)];
            if w.contains("contents()")
                && !guarded_before_write(
                    w,
                    &[
                        "drain_queue()",
                        "drain_all_stage",
                        "gpu_zero_buffer",
                        "zero_fill_safe",
                        "gpu_zero_fill",
                    ],
                )
            {
                still_firing
                    .insert("cpu-write-vs-queued-read/chunk_layer compressor pool warm-up".into());
            }
        }
    }
    // cpu-write-vs-queued-read/moe_routed_step_encode scratch
    {
        let body = read("macos.rs");
        if let Some(at) = body.find("pub(crate) fn moe_routed_step_encode(") {
            let w = &body[at..scan_end(&body, at, 9000)];
            if w.contains("contents()")
                && !guarded_before_write(w, &["drain_queue()", "wait_until_completed"])
            {
                still_firing
                    .insert("cpu-write-vs-queued-read/moe_routed_step_encode scratch".into());
            }
        }
    }
    // doc-vs-reality/new_output_buffer zero-fill safety claim
    if fresh_write_claims_contradict(&read("macos.rs"), &read("deferred.rs")) {
        still_firing.insert("doc-vs-reality/new_output_buffer zero-fill safety claim".into());
    }
    // doc-vs-reality/slice_out_f32_page_isolated
    {
        let body = read("deferred.rs");
        let at = body.find("pub fn slice_out_f32_page_isolated").unwrap();
        let doc_lo = body[..at]
            .rfind("    /// Like [`Self::slice_out_f32`]")
            .unwrap_or(0);
        let doc = &body[doc_lo..at];
        let external = all_src().into_iter().any(|(file, b)| {
            !file.ends_with("deferred.rs") && b.contains("slice_out_f32_page_isolated")
        });
        if doc.contains("THE B>=4 BATCHED-DECODE RACE FIX")
            && !(doc.contains("REFUTED") || doc.contains("PROVEN not to fix"))
            && !external
        {
            still_firing.insert("doc-vs-reality/slice_out_f32_page_isolated".into());
        }
    }

    let declared: BTreeSet<String> = KNOWN_DEBT.iter().map(|(k, _)| k.to_string()).collect();
    let fixed: Vec<&String> = declared.difference(&still_firing).collect();
    assert!(
        fixed.is_empty(),
        "\n\nKNOWN_DEBT is STALE — these entries no longer fire, i.e. they were FIXED:\n\
         {fixed:#?}\n\n\
         Delete them from KNOWN_DEBT. A stale allowlist silently swallows the next \
         real occurrence of the same hazard — which is how this bug class survived \
         three published-then-refuted explanations (see 2828ef186).\n"
    );
}

#[test]
fn every_known_debt_entry_states_a_fix() {
    for (id, why) in KNOWN_DEBT {
        assert!(
            why.contains("FIX:") || why.contains("Mitigated"),
            "KNOWN_DEBT entry {id:?} records a hazard but no FIX: line. An allowlist \
             entry without a fix is just a silenced bug."
        );
        assert!(
            why.len() > 80,
            "KNOWN_DEBT entry {id:?} is too terse to be actionable."
        );
    }
}

#[test]
fn violations_ids_are_unique() {
    let v = Violations(
        KNOWN_DEBT
            .iter()
            .map(|(k, w)| (k.to_string(), w.to_string()))
            .collect(),
    );
    assert_eq!(
        v.ids().len(),
        KNOWN_DEBT.len(),
        "duplicate id in KNOWN_DEBT — ids are the join key with the checks"
    );
}
