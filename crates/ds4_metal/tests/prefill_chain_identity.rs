//! Chaining prefill chunks must not change a single bit of the result.
//!
//! `DS4_QWEN_PREFILL_CHAIN` removes the per-chunk CPU wait: chunk N+1 is encoded and
//! committed while chunk N is still executing. That is only legal because chunks are ordered
//! within one Metal queue, so chunk N+1's reads of the KV rings chunk N wrote are already
//! ordered GPU-side. If that reasoning is wrong the failure is a RACE — chunk N+1 reading
//! partially-written K/V — which shows up as drifting logits, not a crash, and would be
//! invisible to any timing benchmark. Hence exact equality, not a tolerance.
//!
//! Mode 2 (commit_keep_open) additionally allows TWO cbs in flight, which is where a
//! write-after-read hazard on pooled scratch buffers would appear if the pool is shared.
//!
//!   DS4_QWEN_GGUF=~/models/Qwen3-4B-Q4_K_M.gguf \
//!     cargo test -p ds4_metal --release --test prefill_chain_identity -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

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

#[test]
#[ignore]
fn chained_prefill_matches_waiting_prefill() {
    let Ok(p) = std::env::var("DS4_QWEN_GGUF") else {
        eprintln!("SKIP: DS4_QWEN_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(
        p.strip_prefix("~/")
            .map(|r| format!("{}/{r}", std::env::var("HOME").unwrap()))
            .unwrap_or(p),
    );
    if !path.is_file() {
        eprintln!("SKIP: not a file: {}", path.display());
        return;
    }
    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let runner = QwenDecodeRunner::open(&path, 16384).expect("runner");

    // Long enough for several chunks at the 1024 default, INCLUDING a ragged tail — the tail
    // takes the padded path, so a chain bug specific to the last boundary is reachable.
    let text = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting the amplitude rose as temperature fell. "
        .repeat(520);
    let prompt: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
    println!("\nprompt = {} tokens", prompt.len());
    // MUST exceed the ~8-11 in-flight cb ceiling (>=12 chunks at the 1024 default). Below it,
    // an unbounded chain passes and then corrupts exactly the long prompts it targets.
    assert!(
        prompt.len() > 12000,
        "prompt must exceed the in-flight cb ceiling"
    );

    let run = |mode: &str| -> Vec<f32> {
        std::env::set_var("DS4_QWEN_PREFILL_CHAIN", mode);
        let mut s = QwenDecodeSession::new(&runner);
        s.prefill(&prompt).expect("prefill");
        s.logits().to_vec()
    };

    let base = run("0");
    for mode in ["1", "2", "3"] {
        let cand = run(mode);
        assert_eq!(base.len(), cand.len(), "mode {mode}: length changed");
        let mut worst = 0.0f32;
        let mut ndiff = 0usize;
        for (a, b) in base.iter().zip(&cand) {
            assert!(b.is_finite(), "mode {mode}: non-finite logit");
            if a != b {
                ndiff += 1;
            }
            worst = worst.max((a - b).abs());
        }
        println!(
            "mode {mode}: argmax {} vs {}  differing logits {ndiff}/{}  max|Δ|={worst:.3e}",
            argmax(&base),
            argmax(&cand),
            base.len()
        );
        assert_eq!(
            ndiff, 0,
            "DS4_QWEN_PREFILL_CHAIN={mode} changed the logits ({ndiff} differ, max|Δ|={worst:.3e}) \
             — chunk N+1 is not correctly ordered after chunk N"
        );
    }
    std::env::remove_var("DS4_QWEN_PREFILL_CHAIN");
    println!("\nboth chained modes bit-identical to the waiting reference");
}

/// Interleaved A/B of the three handoff modes. Interleaved because the GPU is bimodal
/// (~25% clock spread run-to-run): three sequential arms would mostly measure which arm got
/// the good clock. Min AND median must agree before believing a difference.
#[test]
#[ignore]
fn chain_mode_timing() {
    let Ok(p) = std::env::var("DS4_QWEN_GGUF") else {
        eprintln!("SKIP: DS4_QWEN_GGUF unset");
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
    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let runner = QwenDecodeRunner::open(&path, 16384).expect("runner");
    let text = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting the amplitude rose as temperature fell. "
        .repeat(
            std::env::var("CHAIN_REP")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(190),
        );
    let prompt: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();

    let n: usize = std::env::var("CHAIN_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let modes = ["3", "0", "1", "2"];
    let mut t: Vec<Vec<f64>> = vec![Vec::new(); modes.len()];
    // Warm once — the first prefill pays pipeline/weight-cache warmup.
    std::env::set_var("DS4_QWEN_PREFILL_CHAIN", "0");
    QwenDecodeSession::new(&runner)
        .prefill(&prompt)
        .expect("warm");

    for _ in 0..n {
        for (i, m) in modes.iter().enumerate() {
            std::env::set_var("DS4_QWEN_PREFILL_CHAIN", m);
            let mut s = QwenDecodeSession::new(&runner);
            let t0 = std::time::Instant::now();
            s.prefill(&prompt).expect("prefill");
            t[i].push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    std::env::remove_var("DS4_QWEN_PREFILL_CHAIN");
    println!("\nprompt {} tok, n={n}", prompt.len());
    println!(
        "{:>6} {:>10} {:>10} {:>12}",
        "mode", "min_ms", "med_ms", "tok/s(min)"
    );
    let mut base_min = 0.0f64;
    for (i, m) in modes.iter().enumerate() {
        t[i].sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (mn, md) = (t[i][0], t[i][n / 2]);
        if i == 0 {
            base_min = mn;
        }
        println!(
            "{:>6} {:>10.1} {:>10.1} {:>12.0}   {:.3}x",
            m,
            mn,
            md,
            prompt.len() as f64 / (mn / 1e3),
            base_min / mn
        );
    }
}
