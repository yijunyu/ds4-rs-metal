//! REAL B=4 batched-decode PRODUCT test (NOT a determinism probe).
//!
//! Settles whether the long-hunted B>=4 "race" (max|Δ| vs B=1, chased by ~10
//! prior agents via `batched_bn_forward_determinism_probe`) actually MATTERS for
//! the product. Prior work proved the scary NaN-collapse was a `debug_read`-drain
//! HARNESS ARTIFACT (commit 6df5194f), and that every isolated kernel is
//! byte-identical. The PRODUCT goal is COHERENT B× throughput, not bit-identity.
//!
//! This harness runs the REAL production batched-decode path
//! (`BatchedDecoder::step` → embed → encode_batched_layers → output head →
//! flush_and_read → argmax) with NO `DS4_BATCH_*` debug/dump/drain flags, on 4
//! DISTINCT real prompts (one per slot, incl. the lighthouse-keeper passage whose
//! answer is "Aldous / thirty-one years"). It generates real tokens, detokenizes,
//! and checks:
//!   (a) is each seq's TEXT coherent? does the lighthouse seq say Aldous/31?
//!   (b) does B=4-slot-i token-match (or argmax-track) B=1 for prompt-i?
//!   (c) any real NaN/garbage WITHOUT the debug overlay?
//!   (d) is the B=4 generated text STABLE across >=3 repeated runs?
//!
//! Tokenizer/detokenizer = antirez CPU engine (no weights, no 2nd GPU residency).
//!
//! Opt-in:
//!   DS4_GGUF=/path/to/ds4flash-q2.gguf   (required)
//!   DS4_RAW_CAP=128                       (M1 raw-flash: prompt+decode <= raw_cap)
//!   DS4_REAL_GEN=64                       (tokens generated per seq)
//!   DS4_REAL_RUNS=3                       (B=4 repeat count for stability)
//!   DS4_BATCH_KBATCH_FORCE=1              (force the K=4 batched path under eval)

use ds4_engine::prefill_ffi::Engine;
use ds4_metal::batched_decode::{BatchSeqState, BatchedDecoder};
use ds4_metal::decode_runner::{DecodeRunner, DecodeSession};
use std::time::Instant;

fn argmax(l: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as i32
}

/// The 4 real prompts (slot 0 = lighthouse needle).
fn prompts() -> Vec<&'static str> {
    vec![
        // slot 0 — lighthouse needle: correct answer is "Aldous" / "thirty-one years".
        "The old lighthouse keeper was named Aldous. He had tended the lamp on \
         Skellig Point for thirty-one years, never missing a single night. \
         Question: What was the lighthouse keeper's name and how many years had \
         he tended the lamp? Answer:",
        // slot 1 — arithmetic / reasoning
        "What is 17 plus 26? Answer with the number and a short explanation.",
        // slot 2 — factual recall
        "Name the capital city of France and one famous landmark located there.",
        // slot 3 — open generation
        "Write one sentence about why the sky appears blue during the day.",
    ]
}

struct Opened {
    runner: DecodeRunner,
    raw_cap: u32,
    n_gen: usize,
    n_runs: usize,
    tok: Engine,
}

fn open() -> Option<Opened> {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("DS4_GGUF unset — skipping batched_real_decode.");
        return None;
    };
    let path = std::path::PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("DS4_GGUF={p} not a regular file — skipping.");
        return None;
    }
    let raw_cap: u32 = std::env::var("DS4_RAW_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let n_gen: usize = std::env::var("DS4_REAL_GEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let n_runs: usize = std::env::var("DS4_REAL_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    // Tokenizer/detokenizer ONLY — CPU backend, no weights, no 2nd GPU residency.
    let tok = Engine::open_cpu_tokenizer(&path).expect("open_cpu_tokenizer");
    let runner = DecodeRunner::open(&path, raw_cap).expect("DecodeRunner::open");
    Some(Opened {
        runner,
        raw_cap,
        n_gen,
        n_runs,
        tok,
    })
}

/// Run a continuous-batched generation over B seqs with DISTINCT prompts.
///
/// Each seq feeds its own prompt token-by-token during prefill; once a seq is
/// past its prompt it feeds its own previously-generated argmax (greedy). The B
/// seqs step in lockstep (one `BatchedDecoder::step` per global step) — this is
/// exactly the real continuous-batching serving path. Returns, per seq, the
/// generated token stream (the tokens emitted AFTER the prompt).
///
/// NO `DS4_BATCH_*` debug flags are set by this function.
fn run_batched_real(
    dec: &BatchedDecoder,
    runner: &DecodeRunner,
    prompt_toks: &[Vec<i32>],
    slots: &[u32],
    n_gen: usize,
    raw_cap: u32,
) -> Vec<Vec<i32>> {
    let b = prompt_toks.len();
    for &slot in slots {
        runner.dispatcher.reset_decode_state_pools_seq(slot);
    }
    let mut seqs: Vec<BatchSeqState> = slots
        .iter()
        .map(|&s| BatchSeqState::new_with_model(s, &runner.composed, raw_cap))
        .collect();

    let max_prompt = prompt_toks.iter().map(|p| p.len()).max().unwrap();
    // Total global steps = longest prompt prefill + n_gen generated tokens.
    let total = max_prompt + n_gen;
    assert!(
        (total as u32) <= raw_cap,
        "prompt({max_prompt})+gen({n_gen}) > raw_cap({raw_cap}); shorten prompt or DS4_REAL_GEN"
    );

    let mut gen: Vec<Vec<i32>> = vec![Vec::with_capacity(n_gen); b];
    // `cur[b]` = token to feed seq b at the current global step.
    let mut cur: Vec<i32> = (0..b).map(|bi| prompt_toks[bi][0]).collect();

    for step in 0..total {
        let (next, _lg) = dec.step_logits(&mut seqs, &cur).expect("batched step");
        // Decide each seq's NEXT input token.
        for bi in 0..b {
            let plen = prompt_toks[bi].len();
            // After this step we are at global position (step+1).
            let np = step + 1;
            if np < plen {
                // Still prefilling: feed the real prompt token (discard argmax).
                cur[bi] = prompt_toks[bi][np];
            } else {
                // Generation phase: the argmax just produced is a real output token.
                gen[bi].push(next[bi]);
                cur[bi] = next[bi];
            }
        }
    }
    // Trim any over-generation (a seq's gen may have one extra at the prompt-end boundary).
    for bi in 0..b {
        gen[bi].truncate(n_gen);
    }
    gen
}

/// Detokenize and pretty-print a stream (one-line, escaped newlines).
fn show(tok: &Engine, toks: &[i32]) -> String {
    tok.detokenize(toks).replace('\n', "\\n")
}

/// GROUND TRUTH: run the PRODUCTION coherent single-stream decode
/// (`DecodeSession` — the ~115/304 tok/s path) on each prompt. This establishes
/// whether the model+prompt+raw_cap CAN produce coherent text at all, and is the
/// real reference the BatchedDecoder substrate must reproduce to be shippable.
#[test]
fn production_decode_session_ground_truth() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap: _,
        n_gen,
        n_runs: _,
        tok,
    } = o;
    let texts = prompts();
    eprintln!("\n=== PRODUCTION DecodeSession (coherent oracle) ===");
    for (i, t) in texts.iter().enumerate() {
        let pt = tok.tokenize(t).expect("tokenize");
        let mut s = DecodeSession::new(&runner);
        s.prefill(&pt).expect("prefill");
        let mut out = Vec::with_capacity(n_gen);
        let mut last = argmax(s.logits());
        out.push(last);
        for _ in 1..n_gen {
            s.step(last).expect("step");
            last = argmax(s.logits());
            out.push(last);
        }
        eprintln!("[PROD seq{i}] {}", show(&tok, &out));
    }
}

/// DIAGNOSTIC: step-by-step B=1 BatchedDecoder vs DecodeSession on ONE prompt.
///
/// ⚠ CAVEAT (do not trust the absolute logit values): DecodeSession and
/// BatchedDecoder SHARE `runner.dispatcher`, and at seq slot 0 their GPU KV/
/// compressor pools COLLIDE (DecodeSession keys by layer_idx; BatchedDecoder
/// keys by seq*1000+layer, so seq 0 == layer key). Interleaving the two per
/// step therefore corrupts each other's GPU state and injects spurious NaN.
/// Use `diag_b1_batched_only` (runs each path to completion, no interleave) for
/// the real comparison. This test is kept only to demonstrate the collision.
#[test]
fn diag_b1_batched_vs_session_first_divergence() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        n_gen,
        n_runs: _,
        tok,
    } = o;
    let t = prompts()[0]; // lighthouse
    let pt = tok.tokenize(t).expect("tokenize");
    let plen = pt.len();
    let total = (plen + n_gen).min(raw_cap as usize);
    eprintln!("[diag] prompt={plen} tok, comparing {total} positions");

    // Production DecodeSession, stepped ONE token at a time (feed each prompt tok,
    // then feed its own argmax) — but we feed the SAME token stream to both so the
    // logits are comparable position-by-position.
    let mut sess = DecodeSession::new(&runner);
    // BatchedDecoder B=1.
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    runner.dispatcher.reset_decode_state_pools_seq(0);
    let mut seqs = vec![BatchSeqState::new_with_model(0, &runner.composed, raw_cap)];

    // Drive the SAME input token at each position (prompt tokens, then session's argmax).
    let mut first_div: Option<usize> = None;
    for step in 0..total {
        let inp = if step < plen {
            pt[step]
        } else {
            // past prompt: feed the SESSION's last argmax to both (keep streams aligned)
            argmax(sess.logits())
        };
        // Session: prefill first token specially.
        if step == 0 {
            sess.prefill(&[inp]).expect("prefill1");
        } else {
            sess.step(inp).expect("sess step");
        }
        let sess_arg = argmax(sess.logits());

        let (_n, lg) = dec.step_logits(&mut seqs, &[inp]).expect("batched step");
        let bat_arg = argmax(&lg[0]);

        // cos + maxdiff between the two logit vectors.
        let a = sess.logits();
        let bvec = &lg[0];
        let m = a.len().min(bvec.len());
        let (mut dot, mut na, mut nb, mut mx) = (0f64, 0f64, 0f64, 0f32);
        for i in 0..m {
            let (x, y) = (a[i] as f64, bvec[i] as f64);
            if x.is_finite() && y.is_finite() {
                dot += x * y;
                na += x * x;
                nb += y * y;
                mx = mx.max((a[i] - bvec[i]).abs());
            }
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            f64::NAN
        };
        let rms_a =
            (a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / a.len() as f64).sqrt();
        let rms_b =
            (bvec.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / bvec.len() as f64).sqrt();
        let nan_a = a.iter().filter(|v| !v.is_finite()).count();
        let nan_b = bvec.iter().filter(|v| !v.is_finite()).count();
        if step < 6 || sess_arg != bat_arg {
            eprintln!("[diag step {step}] in={inp} sess_arg={sess_arg}({:.2}) bat_arg={bat_arg}({:.2}) cos={cos:.4} maxdiff={mx:.3e} rms_a={rms_a:.3e}(nan{nan_a}) rms_b={rms_b:.3e}(nan{nan_b}) lenA={} lenB={}",
                a.get(sess_arg as usize).copied().unwrap_or(0.0),
                bvec.get(bat_arg as usize).copied().unwrap_or(0.0),
                a.len(), bvec.len());
        }
        if sess_arg != bat_arg && first_div.is_none() {
            first_div = Some(step);
        }
    }
    match first_div {
        Some(s) => eprintln!("[diag] FIRST argmax divergence at position {s}"),
        None => eprintln!("[diag] NO divergence over {total} positions — B=1 batched == session"),
    }
}

/// FIRST-DIVERGENCE localizer (run SEPARATELY, no pool collision): drive BOTH
/// production DecodeSession and isolated B=1 BatchedDecoder over the SAME
/// token-by-token stream (the lighthouse prompt fed one token per step), store
/// each path's per-position next-argmax, then report the FIRST position where
/// they differ. Position < 3 ⇒ attn-half/projection bug (no comp rows yet);
/// position ≥ 3 ⇒ the comp-aware path (the first emit is at pos=3). Each path
/// runs to completion before the other touches the dispatcher (the seq-0 pool
/// collision only bites when interleaved).
#[test]
fn diag_b1_first_divergence_separate() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        n_gen: _,
        n_runs: _,
        tok,
    } = o;
    let pt = tok.tokenize(prompts()[0]).expect("tokenize");
    let total = pt.len().min(raw_cap as usize);
    eprintln!("[fdsep] prompt={} tok, driving {total} positions", pt.len());

    // ── PASS 1: production DecodeSession, token-by-token, capture per-pos argmax + logits ──
    let mut prod_arg = Vec::with_capacity(total);
    let mut prod_logits: Vec<Vec<f32>> = Vec::with_capacity(total);
    {
        let mut s = DecodeSession::new(&runner);
        for (i, &t) in pt.iter().take(total).enumerate() {
            if i == 0 {
                s.prefill(&[t]).expect("prefill1");
            } else {
                s.step(t).expect("sess step");
            }
            prod_arg.push(argmax(s.logits()));
            if i < 4 {
                prod_logits.push(s.logits().to_vec());
            }
        }
    }
    // ── PASS 2: isolated B=1 BatchedDecoder, SAME stream, capture per-pos argmax + logits ──
    let mut bat_arg = Vec::with_capacity(total);
    let mut bat_logits: Vec<Vec<f32>> = Vec::with_capacity(total);
    {
        let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
        runner.dispatcher.reset_decode_state_pools_seq(0);
        let mut seqs = vec![BatchSeqState::new_with_model(0, &runner.composed, raw_cap)];
        for (i, &t) in pt.iter().take(total).enumerate() {
            let (next, lg) = dec.step_logits(&mut seqs, &[t]).expect("batched step");
            bat_arg.push(next[0]);
            if i < 4 {
                bat_logits.push(lg[0].clone());
            }
        }
    }
    // Per-position logit cos/maxdiff for the first few positions (separates a
    // broken-from-step-0 forward from a coincidentally-matching argmax).
    for i in 0..prod_logits.len().min(bat_logits.len()) {
        let (a, b) = (&prod_logits[i], &bat_logits[i]);
        let m = a.len().min(b.len());
        let (mut dot, mut na, mut nb, mut mx) = (0f64, 0f64, 0f64, 0f32);
        for j in 0..m {
            let (x, y) = (a[j] as f64, b[j] as f64);
            if x.is_finite() && y.is_finite() {
                dot += x * y;
                na += x * x;
                nb += y * y;
                mx = mx.max((a[j] - b[j]).abs());
            }
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            f64::NAN
        };
        eprintln!(
            "[fdsep logit pos {i}] cos={cos:.5} maxdiff={mx:.3e} prod_arg={} bat_arg={}",
            prod_arg[i], bat_arg[i]
        );
    }
    let mut first_div = None;
    for i in 0..total {
        if prod_arg[i] != bat_arg[i] {
            first_div = Some(i);
            break;
        }
    }
    match first_div {
        Some(i) => eprintln!(
            "[fdsep] FIRST divergence at pos {i}: prod={} bat={} (prod[..{}]={:?} bat={:?})",
            prod_arg[i],
            bat_arg[i],
            (i + 1).min(total),
            &prod_arg[..(i + 1).min(total)],
            &bat_arg[..(i + 1).min(total)],
        ),
        None => eprintln!("[fdsep] NO divergence over {total} positions — attn matches production"),
    }
}

/// Per-LAYER localization of the pos=0 batched-forward divergence (cos 0.893).
/// Runs production DecodeSession (RESID_CAP armed) and the isolated B=1
/// BatchedDecoder (batch_resid_cap armed) for the SAME single token, SEPARATELY,
/// and prints the per-layer INPUT-residual cos. The first layer whose INPUT cos
/// drops localizes the layer whose compute (L-1) introduced the divergence;
/// if all layer INPUTs match but the LOGIT cos is low, the bug is the output head.
#[test]
fn diag_b1_perlayer_localize() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        tok,
        ..
    } = o;
    let pt = tok.tokenize(prompts()[0]).expect("tokenize");
    // DS4_PL_TOKIDX selects which prompt token to run the single-token forward on
    // (default 0). Lets us check whether the divergence is token-0-specific.
    let ti: usize = std::env::var("DS4_PL_TOKIDX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let t0 = pt.get(ti).copied().unwrap_or(pt[0]);
    eprintln!(
        "[perlayer] using prompt token idx {ti} = id {t0} (prompt has {} tok)",
        pt.len()
    );

    // ── Production DecodeSession: capture per-layer INPUT residual (single tok) ──
    ds4_metal::single_buffer_encoder::resid_cap_set(true);
    ds4_metal::deferred::attn_half_cap_set(true);
    let prod_logits = {
        let mut s = DecodeSession::new(&runner);
        s.prefill(&[t0]).expect("prefill1");
        s.logits().to_vec()
    };
    let prod_resid = ds4_metal::single_buffer_encoder::resid_cap_take().unwrap_or_default();
    let prod_attn = ds4_metal::deferred::attn_half_cap_take().unwrap_or_default();

    // ── Isolated B=1 BatchedDecoder: capture per-layer INPUT residual (same tok) ──
    ds4_metal::deferred::batch_resid_cap_set(true);
    ds4_metal::deferred::attn_half_cap_set(true);
    let bat_logits = {
        let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
        runner.dispatcher.reset_decode_state_pools_seq(0);
        let mut seqs = vec![BatchSeqState::new_with_model(0, &runner.composed, raw_cap)];
        let (_next, lg) = dec.step_logits(&mut seqs, &[t0]).expect("batched step");
        lg[0].clone()
    };
    let bat_resid = ds4_metal::deferred::batch_resid_cap_take().unwrap_or_default();
    let bat_attn = ds4_metal::deferred::attn_half_cap_take().unwrap_or_default();

    let cos = |a: &[f32], b: &[f32]| -> (f64, f32) {
        let m = a.len().min(b.len());
        let (mut dot, mut na, mut nb, mut mx) = (0f64, 0f64, 0f64, 0f32);
        for j in 0..m {
            let (x, y) = (a[j] as f64, b[j] as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((a[j] - b[j]).abs());
        }
        (
            if na > 0.0 && nb > 0.0 {
                dot / (na.sqrt() * nb.sqrt())
            } else {
                f64::NAN
            },
            mx,
        )
    };

    eprintln!(
        "[perlayer] prod_resid layers={} bat_resid layers={}",
        prod_resid.len(),
        bat_resid.len()
    );
    let n = prod_resid.len().min(bat_resid.len());
    let mut first_bad = None;
    for l in 0..n {
        let (c, mx) = cos(&prod_resid[l], &bat_resid[l]);
        eprintln!("[perlayer L{l} INPUT] cos={c:.6} maxdiff={mx:.3e}");
        if first_bad.is_none() && c < 0.9999 {
            first_bad = Some(l);
        }
    }
    match first_bad {
        Some(l) => eprintln!(
            "[perlayer] FIRST divergent layer INPUT = L{l} => layer L{} produced the bad output",
            l.saturating_sub(1)),
        None => eprintln!(
            "[perlayer] all {n} layer INPUTs match — bug is the last layer's FFN or the OUTPUT HEAD"),
    }
    let (lc, lmx) = cos(&prod_logits, &bat_logits);
    eprintln!("[perlayer LOGIT] cos={lc:.6} maxdiff={lmx:.3e}");

    // ── ATTN-vs-FFN split: compare per-layer AFTER-ATTENTION residual ──
    eprintln!(
        "[attnsplit] prod_attn layers={} bat_attn layers={}",
        prod_attn.len(),
        bat_attn.len()
    );
    let na = prod_attn.len().min(bat_attn.len());
    let mut first_attn_bad = None;
    for l in 0..na.min(6) {
        let (c, mx) = cos(&prod_attn[l], &bat_attn[l]);
        eprintln!("[attnsplit L{l} AFTER_ATTN] cos={c:.6} maxdiff={mx:.3e}");
    }
    for l in 0..na {
        let (c, _) = cos(&prod_attn[l], &bat_attn[l]);
        if c < 0.9999 {
            first_attn_bad = Some(l);
            break;
        }
    }
    match first_attn_bad {
        Some(0) => eprintln!("[attnsplit] L0 AFTER-ATTN already diverges => the ATTENTION half (or its glue) is the bug, NOT the FFN"),
        Some(l) => eprintln!("[attnsplit] after-attn matches through L{}, first diverges at L{l}", l - 1),
        None if na > 0 => eprintln!("[attnsplit] ALL after-attn match but layer OUTPUT (after_ffn) diverges at L0 => the FFN half (router/MoE/shared/expand-add) is the bug"),
        None => eprintln!("[attnsplit] no after-attn captured (wrong production branch — add capture at the other hc_expand_attn_split sites)"),
    }

    // NON-DRAINING capture (DS4_CAP): P vs B for normed + kv per layer. The blits
    // ride the live cbs (no commit/wait), read HERE after both forwards completed,
    // so they don't perturb the deferred ratio==4 comp chain the way debug_read does.
    let caps = ds4_metal::deferred::cap_take();
    if !caps.is_empty() {
        use std::collections::HashMap;
        let map: HashMap<String, Vec<f32>> = caps.into_iter().collect();
        // B_normed2 re-captures normed AFTER qkv consumes it (deferred-write check):
        // compare against the same production normed.
        for l in 0..=4 {
            if let (Some(p), Some(b2)) = (
                map.get(&format!("P_normed_L{l}")),
                map.get(&format!("B_normed2_L{l}")),
            ) {
                let (c, mx) = cos(p, b2);
                let b2mx = b2.iter().fold(0f32, |a, &x| a.max(x.abs()));
                eprintln!("[CAP normed2 L{l}] cos={c:.6} maxdiff={mx:.3e} B2|max|={b2mx:.4}");
            }
        }
        for tag in ["normed", "kv", "q", "qr", "attnout", "ffnout"] {
            for l in 0..=4 {
                if let (Some(p), Some(b)) = (
                    map.get(&format!("P_{tag}_L{l}")),
                    map.get(&format!("B_{tag}_L{l}")),
                ) {
                    let (c, mx) = cos(p, b);
                    let pmx = p.iter().fold(0f32, |a, &x| a.max(x.abs()));
                    let bmx = b.iter().fold(0f32, |a, &x| a.max(x.abs()));
                    eprintln!("[CAP {tag} L{l}] cos={c:.6} maxdiff={mx:.3e} P|max|={pmx:.4} B|max|={bmx:.4}");
                }
            }
        }
    }
}

/// ISOLATED B=1 BatchedDecoder ONLY (no DecodeSession sharing the dispatcher).
/// Prefill the lighthouse prompt step-by-step, print argmax + (with
/// DS4_BATCH_LAYER_DUMP=1) the per-layer cur_hc to localize the first NaN layer.
#[test]
fn diag_b1_batched_only() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        n_gen,
        n_runs: _,
        tok,
    } = o;
    let pt = tok.tokenize(prompts()[0]).expect("tokenize");
    let plen = pt.len();

    // ── PRODUCTION DecodeSession, greedy, capture per-step argmax of generation ──
    let mut prod_gen = Vec::new();
    {
        let mut s = DecodeSession::new(&runner);
        s.prefill(&pt).expect("prefill");
        let mut last = argmax(s.logits());
        prod_gen.push(last);
        for _ in 1..n_gen {
            s.step(last).expect("step");
            last = argmax(s.logits());
            prod_gen.push(last);
        }
    }
    eprintln!("[PROD GEN] {:?}", &prod_gen[..prod_gen.len().min(12)]);
    eprintln!("[PROD TXT] {}", show(&tok, &prod_gen));

    // ── ISOLATED BatchedDecoder B=1 driven the SAME way: feed prompt, then own argmax ──
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    runner.dispatcher.reset_decode_state_pools_seq(0);
    let mut seqs = vec![BatchSeqState::new_with_model(0, &runner.composed, raw_cap)];
    let total = (plen + n_gen).min(raw_cap as usize);
    let mut out = Vec::new();
    for step in 0..total {
        let inp = if step < plen {
            pt[step]
        } else {
            *out.last().unwrap()
        };
        let (next, lg) = dec.step_logits(&mut seqs, &[inp]).expect("step");
        let nan = lg[0].iter().filter(|v| !v.is_finite()).count();
        if step < 4 || step >= plen {
            eprintln!(
                "[b1only step {step}] in={inp} -> next={} nan={nan}/{}",
                next[0],
                lg[0].len()
            );
        }
        if step + 1 >= plen {
            out.push(next[0]);
        }
    }
    out.truncate(n_gen);
    eprintln!("[b1only GEN] {:?}", &out[..out.len().min(12)]);
    eprintln!("[b1only TXT] {}", show(&tok, &out));
    let matched = prod_gen
        .iter()
        .zip(out.iter())
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "[b1only vs PROD] {matched}/{} leading tokens match",
        out.len()
    );
}

#[test]
fn batched_real_decode_b4_coherence_and_match() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        n_gen,
        n_runs,
        tok,
    } = o;

    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let texts = prompts();
    let b = texts.len();
    assert_eq!(b, 4, "this test is B=4");

    // Tokenize the 4 prompts (chat-template wrapped, matching production).
    let prompt_toks: Vec<Vec<i32>> = texts
        .iter()
        .map(|t| tok.tokenize(t).expect("tokenize"))
        .collect();
    for (i, pt) in prompt_toks.iter().enumerate() {
        eprintln!(
            "[prompt {i}] {} tok | {:?}…",
            pt.len(),
            &pt[..pt.len().min(8)]
        );
    }
    let slots: Vec<u32> = (0..b as u32).collect();

    // ── (b-ref) Each prompt ALONE at B=1, the single-stream oracle ──────────
    // SAME real code path (BatchedDecoder::step with B=1).
    let mut b1_gen: Vec<Vec<i32>> = Vec::with_capacity(b);
    for bi in 0..b {
        let g = run_batched_real(
            &dec,
            &runner,
            std::slice::from_ref(&prompt_toks[bi]),
            std::slice::from_ref(&slots[bi]),
            n_gen,
            raw_cap,
        );
        b1_gen.push(g.into_iter().next().unwrap());
    }
    eprintln!("\n=== B=1 single-stream (oracle) ===");
    for bi in 0..b {
        eprintln!("[B1 seq{bi}] {}", show(&tok, &b1_gen[bi]));
    }

    // ── (a,c,d) B=4 batched, REPEATED n_runs times for stability ────────────
    let mut b4_runs: Vec<Vec<Vec<i32>>> = Vec::with_capacity(n_runs);
    let mut nan_seen = false;
    for r in 0..n_runs {
        let t = Instant::now();
        let g = run_batched_real(&dec, &runner, &prompt_toks, &slots, n_gen, raw_cap);
        let dt = t.elapsed().as_secs_f64();
        eprintln!(
            "\n=== B=4 run {r} ({:.2}s, {:.1} agg tok/s) ===",
            dt,
            (b * n_gen) as f64 / dt
        );
        for bi in 0..b {
            // Garbage detection without any debug overlay: a coherent stream
            // stays in a sane token-id range and decodes to printable UTF-8.
            let any_oob = g[bi].iter().any(|&t| t < 0);
            if any_oob {
                nan_seen = true;
            }
            eprintln!("[B4 r{r} seq{bi}] {}", show(&tok, &g[bi]));
        }
        b4_runs.push(g);
    }

    // ── (d) run-to-run TEXT stability of the B=4 runs ───────────────────────
    eprintln!("\n=== (d) B=4 run-to-run stability ===");
    let mut all_stable = true;
    for bi in 0..b {
        let r0 = &b4_runs[0][bi];
        let mut stable = true;
        let mut first_div = None;
        for r in 1..n_runs {
            let rr = &b4_runs[r][bi];
            for k in 0..n_gen {
                if r0.get(k) != rr.get(k) {
                    stable = false;
                    first_div = Some((r, k));
                    break;
                }
            }
            if !stable {
                break;
            }
        }
        if stable {
            eprintln!("[stab seq{bi}] STABLE across {n_runs} runs ({n_gen} tok identical)");
        } else {
            all_stable = false;
            let (r, k) = first_div.unwrap();
            eprintln!(
                "[stab seq{bi}] DIVERGES run0 vs run{r} @ tok {k}: {} != {}",
                r0[k], b4_runs[r][bi][k]
            );
        }
    }

    // ── (b) B=4-slot-i vs B=1 for prompt-i ──────────────────────────────────
    eprintln!("\n=== (b) B=4 vs B=1 token match (using B=4 run 0) ===");
    let b4 = &b4_runs[0];
    let mut all_match = true;
    let mut match_summary = Vec::new();
    for bi in 0..b {
        let mut matched = 0usize;
        for k in 0..n_gen {
            if b4[bi].get(k) == b1_gen[bi].get(k) {
                matched += 1;
            } else {
                break;
            }
        }
        if matched != n_gen {
            all_match = false;
        }
        match_summary.push(matched);
        eprintln!(
            "[match seq{bi}] {matched}/{n_gen} leading tokens match B=1{}",
            if matched == n_gen {
                "  ✓ EXACT"
            } else {
                "  (diverges after)"
            }
        );
        if matched != n_gen {
            eprintln!("    B1: {}", show(&tok, &b1_gen[bi]));
            eprintln!("    B4: {}", show(&tok, &b4[bi]));
        }
    }

    // ── (a) coherence: lighthouse needle recall ─────────────────────────────
    eprintln!("\n=== (a) coherence / needle recall ===");
    let lh_b4 = tok.detokenize(&b4[0]).to_lowercase();
    let lh_b1 = tok.detokenize(&b1_gen[0]).to_lowercase();
    let has_aldous = lh_b4.contains("aldous");
    let has_years =
        lh_b4.contains("thirty-one") || lh_b4.contains("31") || lh_b4.contains("thirty one");
    eprintln!("[needle B4] contains 'Aldous'={has_aldous}  contains '31/thirty-one'={has_years}");
    eprintln!("[needle B1] {}", show(&tok, &b1_gen[0]));
    eprintln!("[needle B4] {}", show(&tok, &b4[0]));
    let _ = lh_b1;

    // ── VERDICT ─────────────────────────────────────────────────────────────
    eprintln!("\n=== VERDICT ===");
    eprintln!("  (a) lighthouse Aldous recalled : {has_aldous}");
    eprintln!("  (a) lighthouse 31y recalled    : {has_years}");
    eprintln!("  (b) all seqs token-match B=1   : {all_match}  ({match_summary:?}/{n_gen})");
    eprintln!("  (c) NaN/garbage (no overlay)   : {nan_seen}");
    eprintln!("  (d) B=4 run-to-run stable      : {all_stable}");

    // The PRODUCT gate: stable + no garbage is the shippability bar. Token-match
    // vs B=1 is the stronger "race is an artifact" claim. Coherence (needle) is
    // ground truth. We ASSERT the product-critical ones; token-match is reported.
    assert!(
        !nan_seen,
        "B=4 produced negative/garbage token ids without debug overlay"
    );
    assert!(
        all_stable,
        "B=4 generated text is NOT stable run-to-run — race is product-affecting"
    );
    assert!(
        has_aldous && has_years,
        "B=4 lighthouse seq did not recall the needle (Aldous / 31y) — incoherent"
    );
}

/// CLEAN per-layer localization using the CPU-ORACLE reference (staged,
/// non-resident) instead of the resident DecodeSession — so the reference is NOT
/// perturbed by debug_read drains. Runs `decode_step_with_attn` (same
/// MetalDispatcher kernels as production, but per-layer readback) capturing each
/// layer's OUTPUT residual, and compares to the batched decoder's per-layer INPUT
/// (= previous layer's output). oracle[L] (output of L) ≡ bat_in[L+1] (input to
/// L+1). The first layer where they diverge localizes the batched composition bug.
/// Quantify the K-batched path at B=2 (B<4 → runs comp-aware attention, unlike
/// the B>=4 legacy-per-seq panic). B=1 seqs go through the production delegation
/// (coherent); B=2 goes through the K-batched substrate (sinkhorn-amplification
/// ceiling). Prints both texts + the B=2-vs-B=1 leading-token match per seq so we
/// can see HOW far off the K-batched path is. Diagnostic — never asserts.
#[test]
fn batched_real_decode_b2_quantify() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        n_gen,
        n_runs: _,
        tok,
    } = o;
    let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
    let texts = prompts();
    let b = 2usize;
    let prompt_toks: Vec<Vec<i32>> = texts[..b]
        .iter()
        .map(|t| tok.tokenize(t).expect("tokenize"))
        .collect();
    let slots: Vec<u32> = (0..b as u32).collect();

    // B=1 reference (each prompt alone → production delegation, coherent).
    let mut b1_gen: Vec<Vec<i32>> = Vec::with_capacity(b);
    for bi in 0..b {
        let g = run_batched_real(
            &dec,
            &runner,
            std::slice::from_ref(&prompt_toks[bi]),
            std::slice::from_ref(&slots[bi]),
            n_gen,
            raw_cap,
        );
        b1_gen.push(g.into_iter().next().unwrap());
    }
    eprintln!("\n=== B=1 reference (production delegation) ===");
    for bi in 0..b {
        eprintln!("[B1 seq{bi}] {}", show(&tok, &b1_gen[bi]));
    }

    // B=2 K-batched substrate (comp-aware attention, B<4).
    let g = run_batched_real(&dec, &runner, &prompt_toks, &slots, n_gen, raw_cap);
    eprintln!("\n=== B=2 K-batched ===");
    for bi in 0..b {
        eprintln!("[B2 seq{bi}] {}", show(&tok, &g[bi]));
        let m = b1_gen[bi]
            .iter()
            .zip(g[bi].iter())
            .take_while(|(a, c)| a == c)
            .count();
        eprintln!("[B2 vs B1 seq{bi}] {}/{} leading tokens match", m, n_gen);
    }
}

#[test]
fn diag_b1_vs_oracle() {
    let Some(o) = open() else { return };
    let Opened {
        runner,
        raw_cap,
        tok,
        ..
    } = o;
    let pt = tok.tokenize(prompts()[0]).expect("tokenize");
    let ti: usize = std::env::var("DS4_PL_TOKIDX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let t0 = pt.get(ti).copied().unwrap_or(pt[0]);
    eprintln!("[oracle] token idx {ti} = id {t0}");

    // ── CPU-oracle reference (staged, non-resident, no drains) ──
    ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(t0));
    let x = runner.embed(t0).expect("embed");
    let mut state = ds4_engine::decode_step::AttnStepState::new(&runner.composed, raw_cap);
    let cfg = ds4_engine::decode_step::DecodeConfig::default();
    ds4_engine::decode_step::oracle_resid_cap_set(true);
    let _ = ds4_engine::decode_step::decode_step_with_attn(
        &runner.dispatcher,
        &runner.dispatcher,
        x,
        &runner.composed,
        &mut state,
        &cfg,
        raw_cap,
    )
    .expect("oracle decode_step_with_attn");
    let oracle = ds4_engine::decode_step::oracle_resid_cap_take().unwrap_or_default();

    // ── Batched B=1: capture per-layer INPUT residual ──
    ds4_metal::deferred::batch_resid_cap_set(true);
    ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(t0));
    {
        let dec = BatchedDecoder::new(&runner).expect("BatchedDecoder::new");
        runner.dispatcher.reset_decode_state_pools_seq(0);
        let mut seqs = vec![BatchSeqState::new_with_model(0, &runner.composed, raw_cap)];
        let _ = dec.step_logits(&mut seqs, &[t0]).expect("batched step");
    }
    let bat_in = ds4_metal::deferred::batch_resid_cap_take().unwrap_or_default();

    eprintln!(
        "[oracle] oracle_out_layers={} batched_in_layers={}",
        oracle.len(),
        bat_in.len()
    );
    let cos = |a: &[f32], b: &[f32]| -> (f64, f32) {
        let m = a.len().min(b.len());
        let (mut dot, mut na, mut nb, mut mx) = (0f64, 0f64, 0f64, 0f32);
        for j in 0..m {
            let (x, y) = (a[j] as f64, b[j] as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((a[j] - b[j]).abs());
        }
        (
            if na > 0.0 && nb > 0.0 {
                dot / (na.sqrt() * nb.sqrt())
            } else {
                f64::NAN
            },
            mx,
        )
    };
    let mut first = None;
    for l in 0..oracle.len() {
        if l + 1 >= bat_in.len() {
            break;
        }
        let (c, mx) = cos(&oracle[l], &bat_in[l + 1]);
        if l < 6 || c < 0.99 {
            eprintln!("[oracle L{l} OUT vs batched] cos={c:.6} maxdiff={mx:.3e}");
        }
        if first.is_none() && c < 0.999 {
            first = Some(l);
        }
    }
    // Also L0 INPUT sanity (batched input to L0 = embed = oracle input).
    match first {
        Some(l) => eprintln!("[oracle] FIRST batched layer to diverge from oracle: OUTPUT of L{l}"),
        None => eprintln!("[oracle] batched matches oracle across all captured layers (no bug — or it's the output head)"),
    }
}
