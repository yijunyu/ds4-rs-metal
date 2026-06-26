//! qwen_rar_fidelity — GRADED fidelity gate for the Qwen prefill path.
//!
//! Why this exists: the needle gate (`scripts/ds4_needle_fidelity_gate.py`) SATURATED. Both
//! the tiled Q6_K path and the matvec reference scored 6/6 at 3k and 4/4 at 8k even with four
//! near-miss distractors. Both arms perfect means the test cannot discriminate — it says the
//! task was too easy, not that the paths are equivalent. A binary pass/fail metric has no
//! resolution left once the model aces it, so it can never certify a lossy kernel.
//!
//! This is the graded twin of `freegen_fidelity.rs` (which is DS4/GLM `DecodeRunner`-based)
//! for the Qwen session. Metrics, all continuous:
//!
//!   RAR (Reference Agreement Rate) — teacher-force the reference answer R through the
//!     candidate and count positions where the candidate's argmax equals R's token.
//!     1.0 = the candidate would have emitted R exactly.
//!   FDI (First Divergence Index) — first position where they disagree (len = never).
//!   PPL_ref — perplexity of R under the candidate. Degrades smoothly well before RAR moves,
//!     so it is the sensitive early-warning number.
//!
//! TEACHER FORCING IS THE POINT. Free-running greedy generation diverges under ANY lossy
//! path (the shipped Q4_K tiled path included) because one flipped near-tie cascades — that
//! measures chaos, not fidelity. Forcing R removes the cascade so each position is scored
//! against identical context.
//!
//! Reference = `DS4_QWEN_Q6_MMA=0` (Q6_K matvec), isolating the Q6_K kernel. `DS4_QWEN_MMA=0`
//! would be the WRONG control: it also disables the pre-existing Q4_K tiling.
//!
//!   DS4_QWEN_GGUF=~/models/Qwen3-4B-Q4_K_M.gguf \
//!     cargo test -p ds4_metal --release --test qwen_rar_fidelity -- --ignored --nocapture
//!
//! Env: DS4_QWEN_GGUF (required), RAR_LENS (default "512,2048,6000"), RAR_GEN (default 64),
//!      RAR_REF_ENV / RAR_REF_VAL (which flag defines the REFERENCE arm; default
//!      DS4_QWEN_Q6_MMA=0). Set RAR_REF_ENV=DS4_QWEN_PREFILL_FLASH to gate the attention
//!      kernel instead — a reference that leaves the lever ON measures nothing about it.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

fn argmax(l: &[f32]) -> i32 {
    let mut best = 0i32;
    let mut bv = f32::MIN;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i as i32;
        }
    }
    best
}

/// log P(token) under `l`, via a numerically stable log-softmax.
fn logprob(l: &[f32], t: usize) -> f64 {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let mut sum = 0.0f64;
    for &v in l {
        sum += ((v as f64) - m).exp();
    }
    ((l[t] as f64) - m) - sum.ln()
}

/// Select candidate vs reference. The flag is read per encode call, so the path can be
/// flipped between sessions inside one process — which matters here: both arms MUST share one
/// runner so they see byte-identical weights, and only the kernel differs.
///
/// Parameterized so the gate can certify ANY lossy prefill lever, not just Q6_K:
///   RAR_REF_ENV=DS4_QWEN_Q6_MMA        RAR_REF_VAL=0     (tiled Q6_K GEMM, default)
///   RAR_REF_ENV=DS4_QWEN_PREFILL_FLASH RAR_REF_VAL=0     (Q-blocked tiled attention)
/// Picking the right control matters: a reference that leaves the lever ON measures nothing
/// about it.
fn ref_env() -> (String, String) {
    (
        std::env::var("RAR_REF_ENV").unwrap_or_else(|_| "DS4_QWEN_Q6_MMA".into()),
        std::env::var("RAR_REF_VAL").unwrap_or_else(|_| "0".into()),
    )
}

fn set_path(candidate: bool) {
    let (k, v) = ref_env();
    if candidate {
        std::env::remove_var(&k);
    } else {
        std::env::set_var(&k, &v);
    }
}

/// Long, non-repetitive filler. Repetitive text makes the model over-confident and drives RAR
/// to 1.0 for the wrong reason — the same saturation that made the needle gate useless.
fn build_prompt(approx_tokens: usize) -> String {
    let paras = [
        "The maintenance crew documented an irregular vibration in the turbine housing during \
         the night shift, noting that the amplitude increased whenever ambient temperature fell.",
        "Regional distribution figures for the quarter showed an uneven pattern, with coastal \
         depots absorbing surplus stock while inland routes reported persistent shortfalls.",
        "A revised inspection protocol was circulated, replacing the fixed weekly cadence with \
         a condition-based trigger derived from accumulated operating hours.",
        "The archivist catalogued a set of survey notebooks whose margins contained corrections \
         in at least three different hands, complicating attribution of the original readings.",
        "Simulation of the coolant loop suggested that a modest increase in flow rate would \
         suppress the observed oscillation without exceeding the pump's duty envelope.",
        "Correspondence recovered from the depot office referenced an earlier agreement whose \
         terms were never formally recorded in the operations ledger.",
    ];
    let mut s = String::new();
    let mut i = 0usize;
    while s.split_whitespace().count() < approx_tokens * 3 / 4 {
        s.push_str(paras[i % paras.len()]);
        s.push_str(&format!(" (entry {i}) "));
        i += 1;
    }
    s.push_str("\n\nSummarize the preceding material and state what should be investigated next.");
    s
}

struct Scores {
    rar: f64,
    fdi: usize,
    ppl: f64,
    n: usize,
}

/// Teacher-force `reference` through a fresh session on the current kernel path.
fn score_against(
    runner: &QwenDecodeRunner,
    prompt: &[i32],
    reference: &[i32],
) -> anyhow::Result<Scores> {
    let mut s = QwenDecodeSession::new(runner);
    s.prefill(prompt)?;
    let mut agree = 0usize;
    let mut fdi = reference.len();
    let mut lp_sum = 0.0f64;
    for (i, &tok) in reference.iter().enumerate() {
        let l = s.logits();
        if argmax(l) == tok {
            agree += 1;
        } else if fdi == reference.len() {
            fdi = i;
        }
        lp_sum += logprob(l, tok as usize);
        s.step(tok)?; // force the reference token, not our own argmax
    }
    let n = reference.len();
    Ok(Scores {
        rar: agree as f64 / n as f64,
        fdi,
        ppl: (-lp_sum / n as f64).exp(),
        n,
    })
}

#[test]
#[ignore]
fn qwen_tiled_q6k_rar_vs_matvec() {
    let Ok(p) = std::env::var("DS4_QWEN_GGUF") else {
        eprintln!("SKIP: DS4_QWEN_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(shellexpand(&p));
    if !path.is_file() {
        eprintln!("SKIP: DS4_QWEN_GGUF not a file: {}", path.display());
        return;
    }
    let lens: Vec<usize> = std::env::var("RAR_LENS")
        .unwrap_or_else(|_| "512,2048,6000".into())
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    let gen_len: usize = std::env::var("RAR_GEN")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(64);

    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    // One runner for both arms: identical weights, only the kernel differs.
    let runner = QwenDecodeRunner::open(&path, 16384).expect("runner");

    let (rk, rv) = ref_env();
    println!();
    println!("reference arm: {rk}={rv}  (candidate = that flag unset)");
    println!(
        "{:>7} {:>8} {:>8} {:>8} {:>10} {:>10}",
        "len", "RAR", "FDI", "n", "ppl_cand", "ppl_self"
    );
    let mut worst_rar = 1.0f64;

    for &len in &lens {
        let text = build_prompt(len);
        let prompt: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();

        // 1. REFERENCE arm (matvec) free-runs greedily to produce R.
        set_path(false);
        let reference: Vec<i32> = {
            let mut s = QwenDecodeSession::new(&runner);
            s.prefill(&prompt).expect("ref prefill");
            let mut out = Vec::with_capacity(gen_len);
            for _ in 0..gen_len {
                let t = argmax(s.logits());
                out.push(t);
                s.step(t).expect("ref step");
            }
            out
        };

        // 2. Self-score: teacher-force R back through the SAME path. This must come out at
        //    RAR 1.0 — if it does not, the harness is broken (e.g. sessions leaking KV state
        //    into each other) and any candidate number would be meaningless.
        set_path(false);
        let self_s = score_against(&runner, &prompt, &reference).expect("self score");
        assert!(
            (self_s.rar - 1.0).abs() < 1e-9,
            "harness broken: reference does not reproduce itself under teacher forcing \
             (RAR={:.4} at len={len}); sessions are not isolated",
            self_s.rar
        );

        // 3. CANDIDATE arm (tiled Q6_K), same prompt, same forced tokens.
        set_path(true);
        let cand = score_against(&runner, &prompt, &reference).expect("cand score");

        println!(
            "{:>7} {:>8.4} {:>8} {:>8} {:>10.4} {:>10.4}",
            len, cand.rar, cand.fdi, cand.n, cand.ppl, self_s.ppl
        );
        worst_rar = worst_rar.min(cand.rar);
    }

    set_path(true);
    println!();
    println!("worst RAR across lengths: {worst_rar:.4}");
    // Threshold, not equality: the tiled path is lossy by construction (half A/B tiles), as
    // the shipped Q4_K path already is. RAR 0.95 means at most ~3 of 64 forced positions
    // differ, which is drift; a broken kernel collapses RAR toward chance, not to 0.95.
    assert!(
        worst_rar >= 0.95,
        "tiled Q6_K prefill degraded answer fidelity: worst RAR {worst_rar:.4} < 0.95"
    );
}

/// Expand a leading `~/` — DS4_QWEN_GGUF is typically given with one.
fn shellexpand(p: &str) -> String {
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{home}/{rest}");
        }
    }
    p.to_string()
}
