//! GLM FIDELITY GATE for split-K MLA decode — the graded twin of `qwen_rar_fidelity` for the
//! GLM session, parameterised on `DS4_GLM_SPLITK`.
//!
//! Split-K was measured at 5.88x on the real model but only for SPEED. It changes numerics:
//! the QK dots are reassociated across simdgroup lanes, and the row path replaces two-pass
//! softmax with online softmax. Synthetic tests bound the kernel error at 2-7e-6 against the
//! serial kernel, which is NOT a generation-quality check. This is that check.
//!
//! TEACHER FORCING IS THE POINT. Free-running greedy generation diverges under any numeric
//! change because one flipped near-tie cascades -- that measures chaos, not fidelity. Forcing
//! the reference answer R removes the cascade so every position is scored against identical
//! context.
//!
//!   RAR  = fraction of positions where the candidate's argmax equals the reference token
//!   FDI  = first divergence index (len = never)
//!   PPL  = perplexity of R under the candidate; degrades before RAR moves, so it is the
//!          sensitive early-warning column
//!
//! ⚠ COST. The 211 GB model streams from SSD: prefill is ~0.43 s/token and serial decode is
//! ~0.15 tok/s, so the REFERENCE arm dominates. Keep the prompt short and GLM_RAR_GEN small --
//! this gate is checking numerics, not long-context behaviour.
//!
//!   DS4_GLM_GGUF=... DS4_SSD_STREAM=1 [GLM_RAR_GEN=16] \
//!     cargo test -p ds4_metal --release --test glm_splitk_rar -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::glm5_session::{GlmDecodeRunner, GlmDecodeSession};

fn argmax(l: &[f32]) -> i32 {
    let mut b = 0i32;
    let mut bv = f32::MIN;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            b = i as i32;
        }
    }
    b
}

fn logprob(l: &[f32], t: usize) -> f64 {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let mut sum = 0.0f64;
    for &v in l {
        sum += ((v as f64) - m).exp();
    }
    ((l[t] as f64) - m) - sum.ln()
}

/// `splitk=false` is the REFERENCE (serial kernel); `true` is the candidate.
fn set_path(splitk: bool) {
    std::env::set_var("DS4_GLM_SPLITK", if splitk { "1" } else { "0" });
}

struct Scores {
    rar: f64,
    fdi: usize,
    ppl: f64,
    n: usize,
}

fn score_against(r: &GlmDecodeRunner, prompt: &[i32], reference: &[i32]) -> Scores {
    let mut s = GlmDecodeSession::new(r);
    s.prefill(prompt).expect("prefill");
    let (mut agree, mut fdi, mut lp) = (0usize, reference.len(), 0.0f64);
    for (i, &tok) in reference.iter().enumerate() {
        let l = s.logits();
        if argmax(l) == tok {
            agree += 1;
        } else if fdi == reference.len() {
            fdi = i;
        }
        lp += logprob(l, tok as usize);
        s.step(tok).expect("step"); // force the reference token, not our own argmax
    }
    let n = reference.len();
    Scores {
        rar: agree as f64 / n as f64,
        fdi,
        ppl: (-lp / n as f64).exp(),
        n,
    }
}

#[test]
#[ignore]
fn glm_splitk_rar_vs_serial() {
    let Ok(p) = std::env::var("DS4_GLM_GGUF") else {
        eprintln!("SKIP: DS4_GLM_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(
        p.strip_prefix("~/")
            .map(|r| format!("{}/{r}", std::env::var("HOME").unwrap()))
            .unwrap_or(p),
    );
    if !path.is_file() {
        eprintln!("SKIP: not a file");
        return;
    }
    let gen_len: usize = std::env::var("GLM_RAR_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);

    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let runner = GlmDecodeRunner::open(&path, 4096).expect("runner");

    // Short, non-repetitive. Repetitive text makes the model over-confident and drives RAR to
    // 1.0 for the wrong reason -- the saturation that made the old needle gate useless.
    let text = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting that the amplitude increased whenever ambient \
                temperature fell. Summarise the finding and state what should be investigated.";
    let prompt: Vec<i32> = vocab.encode(text).into_iter().map(|t| t as i32).collect();
    println!("\nprompt = {} tokens, gen = {gen_len}", prompt.len());

    // 1. REFERENCE (serial kernel) free-runs greedily to produce R.
    set_path(false);
    let t0 = std::time::Instant::now();
    let reference: Vec<i32> = {
        let mut s = GlmDecodeSession::new(&runner);
        s.prefill(&prompt).expect("ref prefill");
        let mut out = Vec::with_capacity(gen_len);
        for _ in 0..gen_len {
            let t = argmax(s.logits());
            out.push(t);
            s.step(t).expect("ref step");
        }
        out
    };
    println!("reference generated in {:.0}s", t0.elapsed().as_secs_f64());

    // 2. SELF-SCORE: teacher-force R back through the SAME path. Must be RAR 1.0 -- if not, the
    //    harness is broken (sessions leaking state) and any candidate number is meaningless.
    set_path(false);
    let self_s = score_against(&runner, &prompt, &reference);
    assert!(
        (self_s.rar - 1.0).abs() < 1e-9,
        "harness broken: reference does not reproduce itself (RAR {:.4}); sessions not isolated",
        self_s.rar
    );

    // 3. CANDIDATE (split-K), same prompt, same forced tokens.
    set_path(true);
    let cand = score_against(&runner, &prompt, &reference);
    std::env::remove_var("DS4_GLM_SPLITK");

    println!();
    println!(
        "{:>8} {:>8} {:>6} {:>12} {:>12}",
        "RAR", "FDI", "n", "ppl_cand", "ppl_self"
    );
    println!(
        "{:>8.4} {:>8} {:>6} {:>12.4} {:>12.4}",
        cand.rar, cand.fdi, cand.n, cand.ppl, self_s.ppl
    );
    println!();
    assert!(cand.ppl.is_finite(), "candidate perplexity non-finite");
    assert!(
        cand.rar >= 0.95,
        "split-K MLA degraded answer fidelity: RAR {:.4} < 0.95 (FDI {})",
        cand.rar,
        cand.fdi
    );
}
