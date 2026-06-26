//! SOURCE-LEVEL gate against ALLOCATION-COUNT hazards (no GPU, no model).
//!
//! ── The bug class this locks down ───────────────────────────────────────────
//! Fixed in 6b931cee5 / diagnosed in 1007acdc3 / 1b440d608: the
//! `DS4_MATMUL_K_PERTOK` group loop called `slice_out_f32` (a COPY:
//! `device.new_buffer` + blit) + `matvec_k_q8_0` (a fresh `res`) + `copy_buf_into`
//! PER GROUP → ~2 fresh `StorageModeShared` buffers/group × ~200 groups ×
//! ~5 projections × 43 layers = **~86k allocations inside ONE 43-layer command
//! buffer** → residency collapse under the 81 GB model baseline.
//!
//! The three properties that make this class worth a dedicated test:
//!
//!   1. It is an ALLOCATION-COUNT collapse, not a byte-total one. The buffers in
//!      the confirmed bug were tiny; `encode_router_finalize_k` below allocates
//!      24-BYTE buffers. Byte accounting says "nothing here"; the count is the
//!      defect. Any test that measures MB will miss it.
//!   2. It is PRESSURE-MASKED. The kernel was bit-correct and finite IN ISOLATION
//!      (1b440d608) — it only corrupts at full scale under the ~81 GB baseline. So
//!      a synthetic numerics test CANNOT catch it, and for a long time it read as
//!      a NaN/correctness bug. Per [[ds4-residency-collapse-pressure-masked]]: a
//!      collapse is residency/footprint overflow, never "GPU state".
//!   3. Because of (1)+(2) the only cheap, deterministic, always-runnable gate is
//!      a SOURCE-LEVEL one. Counting live Metal allocations needs a GPU + the
//!      86 GB model; this file needs neither and runs in CI.
//!
//! ── What this file asserts ──────────────────────────────────────────────────
//!   1. `no_new_alloc_in_loop_hazards` — the SET of (file, fn) that allocate
//!      inside a `for`/`while`/`loop` body is a subset of `KNOWN_DEBT`. A new
//!      per-iteration allocation in a NEW function fails the build.
//!   2. `known_debt_is_not_stale` — every `KNOWN_DEBT` entry still allocates in a
//!      loop. Fixing one without deleting its entry fails, so the allowlist can
//!      never silently rot into a list of lies.
//!   3. `pertok_group_loop_stays_zero_alloc` — locks the 6b931cee5 fix itself.
//!   4. `chunk_fast_stack_keeps_the_per_k_alloc_loops_unreachable` — THE load-
//!      bearing one; see below.
//!
//! ── Why (4) matters most ────────────────────────────────────────────────────
//! The default chunk-prefill path is CLEAN, but only because
//! `decode_runner.rs` force-sets a fast-stack of `DS4_CHUNK_*` flags that routes
//! around every per-K alloc loop:
//!   DS4_CHUNK_BATCH_ROUTER=1 → `encode_router_finalize_flat_k` (2 allocs total)
//!                              instead of `encode_router_finalize_k` (2 per K)
//!   K>=128 default          → `mm_id` instead of `encode_moe_and_shared_chain_k`
//!   DS4_CHUNK_FUSED_COMP=1  → the per-position core loop degenerates to `continue`
//! Deleting a flag from that list does not look like a memory change in review —
//! it re-arms a loop that allocates **2 × 3000 × 46 ≈ 276k buffers in one cb**,
//! i.e. ~3× the count that already caused the confirmed 86k collapse. Test (4)
//! makes that a build failure instead of a week of NaN-hunting.
//!
//! Deliberately NOT asserted: exact per-function alloc counts. A count ratchet
//! churns on every refactor and tempts people to bump the number instead of
//! reading the loop. Set-membership answers the question that matters ("did a NEW
//! hot loop start allocating?") and is stable under line-number drift.
//!
//! Pure text analysis: no `metal`, no device, no model. Safe to run anywhere.

use std::collections::BTreeSet;
use std::path::PathBuf;

// ── the analyzer ────────────────────────────────────────────────────────────

/// Helpers that MINT a Metal buffer. `slice_out_f32` is included: it is
/// `device.new_buffer(..) + blit` (deferred.rs) — a copy, not a view, and it was
/// half of the confirmed 86k-buffer bug. `copy_buf_into` is deliberately EXCLUDED:
/// it blits into a caller-owned buffer and allocates nothing.
const ALLOC_FNS: &[&str] = &[
    "alloc_f32",
    "alloc_i32",
    "alloc_u16",
    "upload_f32",
    "upload_i32",
    "upload_u8",
    "upload_u16",
    "slice_out_f32",
    "slice_out_f32_page_isolated",
    "new_buffer",
    "new_input_buffer",
    "new_output_buffer",
];

fn src_path(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join(file)
}

fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(i) => &line[..i],
        None => line,
    }
}

/// True for a line that opens a `for` / `while` / `loop` body.
fn is_loop_header(line: &str) -> bool {
    let t = line.trim_start();
    let t = t.strip_prefix('}').map(|r| r.trim_start()).unwrap_or(t);
    let is_loop = t.starts_with("for ")
        || t.starts_with("while ")
        || t == "loop {"
        || t.starts_with("loop {");
    is_loop && t.contains('{')
}

/// Allocating calls named on `line`. Requires an identifier boundary on both
/// sides and a `(` (or `::<..>(`) after, so `new_buffer_with_bytes_no_copy` does
/// not match `new_buffer`, and a doc mention of a name does not match at all.
fn alloc_calls_in_line(line: &str) -> Vec<&'static str> {
    let b = line.as_bytes();
    let mut found = Vec::new();
    for &name in ALLOC_FNS {
        let mut from = 0usize;
        while let Some(p) = line[from..].find(name) {
            let s = from + p;
            let e = s + name.len();
            let prev_ok = s == 0 || !(b[s - 1].is_ascii_alphanumeric() || b[s - 1] == b'_');
            let end_ok = e >= b.len() || !(b[e].is_ascii_alphanumeric() || b[e] == b'_');
            let mut i = e;
            while i < b.len() && (b[i] as char).is_whitespace() {
                i += 1;
            }
            // optional turbofish: new_output_buffer::<f32>(..)
            if i + 1 < b.len() && b[i] == b':' && b[i + 1] == b':' {
                if let Some(gt) = line[i..].find('>') {
                    i += gt + 1;
                }
            }
            while i < b.len() && (b[i] as char).is_whitespace() {
                i += 1;
            }
            let next_ok = i < b.len() && b[i] == b'(';
            if prev_ok && end_ok && next_ok {
                found.push(name);
                break;
            }
            from = e;
        }
    }
    found
}

/// Nearest preceding `fn` declaration — the function that owns `idx`.
fn enclosing_fn(lines: &[&str], idx: usize) -> String {
    for j in (0..=idx).rev() {
        let t = lines[j].trim_start();
        let t = t
            .strip_prefix("pub(crate) ")
            .or_else(|| t.strip_prefix("pub "))
            .unwrap_or(t);
        let t = t.strip_prefix("async ").unwrap_or(t);
        if let Some(rest) = t.strip_prefix("fn ") {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return name;
            }
        }
    }
    "<unknown>".to_string()
}

/// First top-level `#[cfg(test)]` — production code ends there. Test modules are
/// allowed to allocate in loops (they are not the 43-layer cb).
fn production_cutoff(lines: &[&str]) -> usize {
    lines
        .iter()
        .position(|l| l.trim_start() == "#[cfg(test)]" && !l.starts_with(' '))
        .unwrap_or(lines.len())
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Site {
    file: String,
    func: String,
    line: usize,
    call: String,
    loop_line: usize,
}

fn scan_file(file: &str) -> Vec<Site> {
    let text = std::fs::read_to_string(src_path(file))
        .unwrap_or_else(|e| panic!("alloc_count_regression: cannot read {file}: {e}"));
    let lines: Vec<&str> = text.split('\n').collect();
    let cutoff = production_cutoff(&lines);

    let mut sites = Vec::new();
    let mut depth: i32 = 0;
    let mut loop_stack: Vec<(i32, usize)> = Vec::new(); // (depth at entry, header line)

    for (idx, raw) in lines.iter().enumerate().take(cutoff) {
        let l = strip_line_comment(raw);
        if is_loop_header(l) {
            loop_stack.push((depth, idx + 1));
        }
        if let Some(&(_, loop_line)) = loop_stack.last() {
            for call in alloc_calls_in_line(l) {
                sites.push(Site {
                    file: file.to_string(),
                    func: enclosing_fn(&lines, idx),
                    line: idx + 1,
                    call: call.to_string(),
                    loop_line,
                });
            }
        }
        depth += l.matches('{').count() as i32 - l.matches('}').count() as i32;
        while let Some(&(d, _)) = loop_stack.last() {
            if depth <= d {
                loop_stack.pop();
            } else {
                break;
            }
        }
    }
    sites
}

const SCANNED_FILES: &[&str] = &[
    "deferred.rs",
    "single_buffer_encoder.rs",
    "glm5_stream_metal.rs",
    "batched_decode.rs",
    "compressor.rs",
    "quantized_experts.rs",
    "macos.rs",
    "mtp_bundle.rs",
    "decode_runner.rs",
];

fn scan_all() -> Vec<Site> {
    SCANNED_FILES.iter().flat_map(|f| scan_file(f)).collect()
}

// ── the known-debt allowlist ────────────────────────────────────────────────

/// (file, fn, why-it-is-tolerated-for-now). Every entry allocates inside a loop
/// TODAY. Ranked notes: "LIVE" = reachable under default flags; "LATENT" = one
/// env flag away; "BOUNDED" = trip count is small and fixed.
///
/// To ADD an entry you must justify the trip count as a formula. To REMOVE one,
/// fix the loop — `known_debt_is_not_stale` will then require the deletion.
const KNOWN_DEBT: &[(&str, &str, &str)] = &[
    // ── deferred.rs ────────────────────────────────────────────────────────
    (
        "deferred.rs",
        "encode_glm_matvec_qk_concurrent",
        "BOUNDED: one alloc_f32(d_out) per JOB, and the job list is a literal array at \
         every call site — 3 (q/k/v, qwen_session.rs:1474) or 2 (gate/up, :1557, :1573). \
         Trip count is the number of PROJECTIONS, not K or seq_len, so the formula is \
         3 * 46 layers = 138 allocs per token, flat in sequence length. That is ~600x \
         under the confirmed 86k collapse and cannot grow with context. Distinct from \
         the pertok hazard next door, whose loop WAS seq-scaled (`while r < \
         k_positions`) — that one is fixed, not tolerated.",
    ),
    (
        "deferred.rs",
        "encode_router_finalize_k",
        "R1 LATENT/LIVE: 2 allocs (alloc_i32(6)+alloc_f32(6), 24 B each) per K per \
         layer. Unreachable in default chunk prefill (DS4_CHUNK_BATCH_ROUTER=1 → \
         encode_router_finalize_flat_k). LIVE at K<=8 (spec-decode/MTP) = 736/step. \
         If BATCH_ROUTER is ever dropped from the fast-stack: 2*3000*46 = ~276k \
         allocs in ONE cb = 3x the confirmed 86k collapse. FIX: mirror \
         encode_router_finalize_flat_k (deferred.rs:~11215) — one flat alloc_i32(K*k_top) \
         + one flat alloc_f32(K*k_top), bind outputs at byte offset k*k_top*4. The \
         INPUT is ALREADY offset-bound (set_buffer(1, probs_k, k64*probs_per_k_bytes)), \
         so this is half-done already.",
    ),
    (
        "deferred.rs",
        "encode_moe_and_shared_chain_k",
        "R2 LIVE(K<128): alloc_f32(d_embd) `temp_normed` per K per layer, purely to \
         hand the K=1 chain a zero-offset copy of normed_k row k. The big MoE scratch \
         in this loop is ALREADY pooled (see the note at deferred.rs:~13294) — this \
         is the one that was left fresh. FIX: pooled_scratch_f32(\"moe_temp_normed\", \
         d_embd); the blit writes the full extent before any read, satisfying the \
         INTRA-layer pooled-scratch contract.",
    ),
    (
        "deferred.rs",
        "encode_ffn_chain_k",
        "R3 LIVE(K<128, hash layers): the `hash_k1` branch builds sel_wt_k as K pairs \
         of new_input_buffer(6 elems) = 2 allocs per K per layer, then calls \
         encode_moe_and_shared_chain_k (R2) which adds a 3rd. Default when \
         k_positions<128 (DS4_HASH_MM_ID unset). FIX: build two flat Vec<i32>/Vec<f32> \
         of K*6 on the CPU, upload ONCE, bind at offsets.",
    ),
    (
        "deferred.rs",
        "encode_attn_chain_k",
        "R5 LIVE(spec-decode K<=8): per kk = slice_out_f32(normed row) + 2x matvec_f32 \
         (each mints a fresh output) + on emit compressor_pool_ratio4 + rms_norm_mul \
         => ~5-8 allocs per kk per layer. FIX: the two per-token matvec_f32 share one \
         weight — batch them the way compressor::comp_proj_k already does for the \
         chunk path (one matmul_k over all K), or bind via *_offset_into.",
    ),
    (
        "deferred.rs",
        "hc_collapse_norm_k",
        "R6 LIVE(K<32): alloc_f32(hc_dim) row + blit per k, plus the inner K=1 \
         hc_collapse_norm's own split/cur/normed. The fused path (DS4_HC_COLLAPSE_K_FUSE \
         != 0, default ON) early-returns for K>=32, so prefill never reaches this; \
         decode/spec do. FIX: pooled_scratch_f32(\"hc_row\", hc_dim).",
    ),
    (
        "deferred.rs",
        "rope_tail_q_heads_in_place_k",
        "R8 LATENT: new_input_buffer(&[pos as i32]) — a FOUR-BYTE Metal buffer per K \
         position — solely to pass a scalar. Dormant: DS4_ROPE_K_FUSE (default ON, \
         `!= Ok(\"0\")`) early-returns to the fused path. Re-armed by ROPE_K_FUSE=0, \
         which at K=3000 x 46 layers mints ~138k 4-byte buffers in one cb. FIX: \
         set_scalar_bytes(enc, i, &pos) like every other scalar in this file; the \
         sibling line already computes a byte_offset, so no buffer is needed.",
    ),
    (
        "deferred.rs",
        "encode_layer_k_batched",
        "BOUNDED: slice_out_f32 per sequence in the batched-decode B loop. Trip = B \
         (small, ~4-8), not K/n_kv/prompt-len. Watch if B ever scales.",
    ),
    (
        "deferred.rs",
        "matvec_k_q8_0",
        "BOUNDED: slice_out_f32 in the K!={1,2,4,8} fallback loop. The hot K in {1,2,4,8} \
         takes the kernel branch. Same shape as the 6b931cee5 bug; fix with the same \
         *_offset_into pattern if it ever goes hot.",
    ),
    (
        "deferred.rs",
        "matmul_k_q8_0",
        "BOUNDED: as matvec_k_q8_0 — K-fallback loop only.",
    ),
    // ── single_buffer_encoder.rs ──────────────────────────────────────────
    (
        "single_buffer_encoder.rs",
        "encode_first_half_inner",
        "R7 LIVE (default per-token path): ~21 upload_f32/alloc_i32 sites inside \
         `for layer_idx in 0..l_split.0`, e.g. upload_f32(&state.cur_hc) (64 KB) re-\
         uploaded per layer. ~21 x 46 = ~966 allocs per token, all in ONE cb (this is \
         the single-buffer encoder). Two of them are weight_f32_lean_opt placeholders \
         (see the dedicated note below). FIX: hoist the loop-invariant uploads \
         (cur_hc / hc_split_post_attn / hc_split_comb_attn) above the layer loop, or \
         pooled_scratch_f32 + a single blit.",
    ),
    (
        "single_buffer_encoder.rs",
        "chunk_attn_core_comp_idx",
        "GUARDED: the `for i in 0..k_positions` core. Under the default fast-stack \
         (BATCHED_IDX+ATTN_NOSYNC+FUSED_COMP all =1) the body degenerates to \
         `if fused_comp { continue; }` and allocates NOTHING. Fires only if a layer is \
         !indexer_active or a flag is cleared: then ~8 slice_out_f32 x K x layers. \
         Reachability is locked by `chunk_fast_stack_keeps_the_per_k_alloc_loops_unreachable`.",
    ),
    (
        "single_buffer_encoder.rs",
        "chunk_attn_core_comp_noidx",
        "GUARDED + K-PROPORTIONAL BYTES: the nosync branch (default; ratio==128 layers) \
         early-returns before the per-position loop, but it first materializes an \
         IDENTITY selection matrix — `for _ in 0..k_positions { sel.extend(&row) }` then \
         upload_i32 — which is 1 alloc but K*n_comp i32 (~276 KB/layer at K=3000, \
         ratio=128). Every token gets a byte-identical row. FIX: pass n_comp and let \
         the kernel synthesize sel[i]=i.",
    ),
    (
        "single_buffer_encoder.rs",
        "chunk_attn_core_raw",
        "GUARDED: per-position loop is dead under nosync (default; early return). \
         Same shape as the idx core.",
    ),
    // ── glm5_stream_metal.rs (GLM-5.2 lane) ───────────────────────────────
    (
        "glm5_stream_metal.rs",
        "moe_gpu_experts_hot",
        "R9 LIVE (GLM-5.2 decode): upload_f32(&act) + a fresh matvec output per EXPERT \
         => 2 allocs x n_active(~8) x layers(46) = ~736 per token. Trip scales with \
         n_active. FIX: one flat act buffer of n_active*inter, bind per expert at offset.",
    ),
    (
        "glm5_stream_metal.rs",
        "moe_routed_scoped",
        "R9 LIVE (GLM-5.2): per-expert upload_f32 in the inline-expert loops.",
    ),
    (
        "glm5_stream_metal.rs",
        "try_moe_decode_batched",
        "R9 LIVE (GLM-5.2): per-expert upload_f32.",
    ),
    // ── misc ──────────────────────────────────────────────────────────────
    (
        "batched_decode.rs",
        "step_logits",
        "BOUNDED + default-off: slice_out_f32 per seq, gated by \
         DS4_BATCH_OUTPUT_HEAD_PERSEQ (=Some(\"1\"), default off). Trip = B.",
    ),
    (
        "mtp_bundle.rs",
        "run_mtp_chain_drafts",
        "BOUNDED: upload_f32 per draft iteration; trip = n_drafts (small).",
    ),
];

fn debt_set() -> BTreeSet<(String, String)> {
    KNOWN_DEBT
        .iter()
        .map(|(f, n, _)| (f.to_string(), n.to_string()))
        .collect()
}

// ── tests ───────────────────────────────────────────────────────────────────

/// A NEW function that allocates inside a hot loop fails here. This is the guard
/// the 86k-buffer collapse did not have.
#[test]
fn no_new_alloc_in_loop_hazards() {
    let sites = scan_all();
    let allowed = debt_set();

    let mut unexpected: Vec<&Site> = sites
        .iter()
        .filter(|s| !allowed.contains(&(s.file.clone(), s.func.clone())))
        .collect();
    unexpected.sort();

    if !unexpected.is_empty() {
        let mut msg = String::from(
            "\nNEW allocation-count hazard: a buffer is minted INSIDE a loop body.\n\
             This is the shape of the confirmed ~86k-buffer footprint collapse\n\
             (6b931cee5) — where the kernel was bit-correct in isolation and only\n\
             corrupted at full scale, so it read as a NaN bug for a long time.\n\n\
             Offending sites:\n",
        );
        for s in &unexpected {
            msg.push_str(&format!(
                "  {}:{}  fn {}  -> {}()   [loop opens at line {}]\n",
                s.file, s.line, s.func, s.call, s.loop_line
            ));
        }
        msg.push_str(
            "\nBefore adding these to KNOWN_DEBT, try the codebase's existing\n\
             zero-alloc patterns:\n\
             \n\
             1. BYTE-OFFSET BIND (the 6b931cee5 fix, strongest):\n\
                `BatchScope::matvec_k_q8_0_offset_into` — allocate ONE output up\n\
                front and bind src/dst at byte offsets via `enc.set_buffer(i, buf,\n\
                off)`. Removes the slice copy, the fresh result AND the blit.\n\
             2. POOLED SCRATCH: `BatchScope::pooled_scratch_f32(key, n)` /\n\
                `pooled_scratch_u16` — one buffer per (key, n) reused across\n\
                layers/iterations, pinned resident on first touch. CONTRACT: the key\n\
                must name an INTRA-layer buffer whose producer writes the FULL extent;\n\
                never pool a cross-layer carrier (cur_hc / after_ffn_k), and never let\n\
                two SIMULTANEOUSLY-LIVE consumers share a key (see pool_alias_regression.rs).\n\
             3. PERSISTENT KEYED STATE: the `*_or_alloc` family in macos.rs\n\
                (`kv_buffer_or_alloc`, `flash_scratch_or_alloc`,\n\
                `compressor_state_kv_or_alloc`, `comp_ring_or_alloc`, ...) — allocate\n\
                once per layer, grow on demand, reuse forever.\n\
             4. SCALARS ARE NOT BUFFERS: `set_scalar_bytes(enc, idx, &v)` instead of\n\
                `new_input_buffer(dev, &[v])`.\n\
             5. WEIGHTS ARE CACHED: `weight_f32` / `weight_q8_0_raw` are already\n\
                identity-keyed caches — never re-upload a weight per iteration.\n",
        );
        panic!("{msg}");
    }
}

/// The allowlist must describe reality. If you fixed a loop, delete its entry —
/// otherwise the list decays into folklore and stops gating anything.
#[test]
fn known_debt_is_not_stale() {
    let sites = scan_all();
    let live: BTreeSet<(String, String)> = sites
        .iter()
        .map(|s| (s.file.clone(), s.func.clone()))
        .collect();

    let stale: Vec<&(&str, &str, &str)> = KNOWN_DEBT
        .iter()
        .filter(|(f, n, _)| !live.contains(&(f.to_string(), n.to_string())))
        .collect();

    assert!(
        stale.is_empty(),
        "\nKNOWN_DEBT lists (file, fn) entries that NO LONGER allocate in a loop.\n\
         Either the hazard was fixed (then DELETE the entry — good news), or the\n\
         function was renamed/moved (then UPDATE it, the gate is currently blind\n\
         to that function).\n\nStale entries: {:#?}\n",
        stale
            .iter()
            .map(|(f, n, _)| format!("{f}::{n}"))
            .collect::<Vec<_>>()
    );
}

/// Locks the 6b931cee5 fix: the DS4_MATMUL_K_PERTOK group loop must keep using the
/// byte-offset bind and must NOT regain a per-group slice copy / fresh result.
#[test]
fn pertok_group_loop_stays_zero_alloc() {
    let text = std::fs::read_to_string(src_path("deferred.rs")).unwrap();

    assert!(
        text.contains("fn matvec_k_q8_0_offset_into"),
        "matvec_k_q8_0_offset_into is GONE. It is the zero-alloc byte-offset bind that \
         fixed the ~86k-buffer collapse in the DS4_MATMUL_K_PERTOK group loop (6b931cee5). \
         If it was renamed, update this test; if it was reverted, the collapse is back."
    );

    // Isolate the PERTOK group loop and assert it mints nothing per group.
    // Anchor on the flag CHECK, not the bare flag name: the zero-alloc fix added a doc
    // comment mentioning DS4_MATMUL_K_PERTOK ABOVE the branch, so a `.find` on the name
    // alone lands in prose and the window below never reaches the real loop.
    let anchor = text
        .find(r#"std::env::var("DS4_MATMUL_K_PERTOK")"#)
        .expect("DS4_MATMUL_K_PERTOK branch not found in deferred.rs");
    let region = &text[anchor..(anchor + 1400).min(text.len())];
    let loop_start = region
        .find("while r < k_positions")
        .expect("PERTOK group loop `while r < k_positions` not found after the flag check");
    let body = &region[loop_start..];
    let body = &body[..body.find("return Ok(out)").unwrap_or(body.len())];

    for forbidden in ["slice_out_f32", "copy_buf_into"] {
        assert!(
            !body.contains(forbidden),
            "The DS4_MATMUL_K_PERTOK group loop calls `{forbidden}` again.\n\
             That is EXACTLY the 6b931cee5 regression: slice_out_f32 (new_buffer+blit) +\n\
             a fresh matvec result + copy_buf_into, per group, produced ~86k\n\
             StorageModeShared buffers in one 43-layer cb → residency collapse under the\n\
             81 GB baseline. It will pass every isolated correctness test and fail only\n\
             at full scale, as a NaN. Use matvec_k_q8_0_offset_into.\n\nLoop body:\n{body}"
        );
    }
}

/// THE load-bearing test. The default chunk-prefill path is alloc-clean ONLY
/// because decode_runner.rs force-sets these flags; each one routes around a
/// per-K allocation loop. Dropping one is invisible in review and re-arms a loop
/// that mints ~276k buffers in a single cb at K=3000.
#[test]
fn chunk_fast_stack_keeps_the_per_k_alloc_loops_unreachable() {
    let runner = std::fs::read_to_string(src_path("decode_runner.rs")).unwrap();

    // The forced-flag array in DecodeSession::prefill (~line 1746).
    let start = runner
        .find("for flag in [")
        .expect("decode_runner.rs: the forced chunk fast-stack array `for flag in [` is gone");
    let end = runner[start..]
        .find(']')
        .map(|i| start + i)
        .expect("decode_runner.rs: unterminated fast-stack array");
    let stack = &runner[start..end];

    // Each flag => the alloc loop it makes unreachable.
    let required: &[(&str, &str)] = &[
        (
            "DS4_CHUNK_BATCH_ROUTER",
            "=0 routes the MoE router to encode_router_finalize_k, which allocates 2 \
             buffers PER K PER LAYER: 2 x 3000 x 46 = ~276k allocs in one cb (~3x the \
             confirmed 86k collapse). =1 uses encode_router_finalize_flat_k (2 total).",
        ),
        (
            "DS4_CHUNK_FUSED_COMP",
            "=0 re-arms the per-position body of chunk_attn_core_comp_idx (~8 \
             slice_out_f32 per position x K x layers) instead of `continue`.",
        ),
        (
            "DS4_CHUNK_ATTN_NOSYNC",
            "=0 disables the batched early-return in chunk_attn_core_raw / \
             chunk_attn_core_comp_noidx AND (via `let nosync = ...` in the idx core) \
             disables FUSED_COMP, re-arming the per-position loops.",
        ),
        (
            "DS4_CHUNK_BATCHED_IDX",
            "=0 makes `nosync` false in chunk_attn_core_comp_idx, which cascades to \
             fused_comp=false and re-arms the per-position allocs.",
        ),
        (
            "DS4_CHUNK_POOL_SCRATCH",
            "=0 turns pooled_scratch_f32 into a plain per-call alloc_f32 (see its early \
             return), un-bounding the per-cb transient footprint the pool exists to cap.",
        ),
    ];

    for (flag, why) in required {
        assert!(
            stack.contains(flag),
            "\n{flag} was removed from the forced chunk fast-stack in decode_runner.rs.\n\n\
             {why}\n\n\
             This is an ALLOCATION-COUNT hazard, not a byte-total one: the buffers are\n\
             tiny (24 B for the router pair). It will not show up as a memory regression\n\
             in any MB-based metric, will be bit-correct in isolation, and will surface\n\
             only at full scale under the ~81 GB model baseline as degenerate output —\n\
             the exact misdiagnosis trail of 1007acdc3 / 1b440d608.\n\n\
             If this flag was intentionally retired, the loop it guarded must be made\n\
             zero-alloc FIRST (byte-offset bind or pooled_scratch_f32), then update\n\
             KNOWN_DEBT and this list.\n"
        );
    }
}

/// Reference report — run with `--nocapture` to see every in-loop alloc site
/// ranked by count. Not an assertion; a map for whoever picks up the fixes.
#[test]
fn report_alloc_in_loop_sites() {
    let sites = scan_all();
    let mut by_fn: std::collections::BTreeMap<(String, String), Vec<&Site>> = Default::default();
    for s in &sites {
        by_fn
            .entry((s.file.clone(), s.func.clone()))
            .or_default()
            .push(s);
    }
    let mut ranked: Vec<_> = by_fn.into_iter().collect();
    ranked.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));

    println!("\n=== ds4_metal: allocations inside loop bodies (production code only) ===");
    for ((file, func), v) in &ranked {
        println!("\n{file}::{func}  — {} site(s)", v.len());
        for s in v {
            println!("    L{}: {}()  [loop L{}]", s.line, s.call, s.loop_line);
        }
    }
    println!(
        "\nTotal: {} site(s) across {} function(s).",
        sites.len(),
        ranked.len()
    );
}
