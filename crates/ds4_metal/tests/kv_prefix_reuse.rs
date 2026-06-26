//! KV PREFIX REUSE: correctness + speedup.
//!
//! The GPU K/V rings are owned by the dispatcher (fixed kv_buffer_or_alloc ids) and shared by
//! every session on a runner, so a prompt that EXTENDS the previous one only needs its suffix
//! prefilled. Measured on real Claude Code traffic, 78-98% of a prompt is a prefix of the
//! previous one.
//!
//! ⚠ NOT expected bit-identical. Resuming at pos=LCP changes the chunk boundaries, so query
//! blocks contain different companions and the online softmax accumulates in a different order.
//! The gate is therefore agreement in the ARGMAX and a small numeric delta, not equality — and
//! a large delta means the reused KV is wrong, not that rounding differs.
//!
//! ⚠ MUST RUN SERIALLY: `-- --test-threads=1`. These tests share the runner's resident-KV
//! record AND the GPU rings, so running them concurrently (cargo's default) makes each clobber
//! the other's resident prefix -- which is the very hazard this feature documents. Run in
//! parallel, the reuse arm silently stops reusing and the speedup reads ~1.9x instead of ~6x.
//!
//!   DS4_QWEN_GGUF=... cargo test -p ds4_metal --release --test kv_prefix_reuse \
//!     -- --ignored --nocapture --test-threads=1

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
fn reuse_matches_full_prefill() {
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

    // A conversation that GROWS: B extends A, like a chat turn appending to history.
    let base = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting the amplitude rose as temperature fell. "
        .repeat(160);
    let ext = "A revised inspection protocol was then circulated to every depot, replacing the \
               fixed weekly cadence with a condition-based trigger. "
        .repeat(20);
    let a: Vec<i32> = vocab.encode(&base).into_iter().map(|t| t as i32).collect();
    let b: Vec<i32> = vocab
        .encode(&(base.clone() + &ext))
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let lcp = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    println!(
        "\nA={} tok  B={} tok  shared prefix={} ({:.0}% of B)",
        a.len(),
        b.len(),
        lcp,
        100.0 * lcp as f64 / b.len() as f64
    );
    assert!(lcp > 256, "test prompts must share a usable prefix");

    let time_prefill = |toks: &[i32]| -> (f64, Vec<f32>) {
        let mut s = QwenDecodeSession::new(&runner);
        let t0 = std::time::Instant::now();
        s.prefill(toks).expect("prefill");
        (t0.elapsed().as_secs_f64() * 1e3, s.logits().to_vec())
    };

    // REFERENCE: full prefill of B, reuse disabled.
    std::env::remove_var("DS4_KV_REUSE");
    let (_warm, _) = time_prefill(&b);
    let (ms_full, lg_full) = time_prefill(&b);

    // REUSE: prefill A (which publishes the resident prefix), then B with reuse on.
    std::env::set_var("DS4_KV_REUSE", "1");
    std::env::set_var("DS4_KV_REUSE_PROF", "1");
    let _ = time_prefill(&a);
    let (ms_reuse, lg_reuse) = time_prefill(&b);
    std::env::remove_var("DS4_KV_REUSE");
    std::env::remove_var("DS4_KV_REUSE_PROF");

    let worst = lg_full
        .iter()
        .zip(&lg_reuse)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = lg_full.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let ndiff = lg_full
        .iter()
        .zip(&lg_reuse)
        .filter(|(x, y)| x != y)
        .count();
    println!(
        "full  {ms_full:.1} ms   reuse {ms_reuse:.1} ms   {:.2}x",
        ms_full / ms_reuse
    );
    println!(
        "argmax full={} reuse={}   differing {ndiff}/{}  max|Δ|={worst:.3e}  norm={:.2e}",
        argmax(&lg_full),
        argmax(&lg_reuse),
        lg_full.len(),
        worst / scale.max(1e-9)
    );

    assert!(
        lg_reuse.iter().all(|v| v.is_finite()),
        "reuse produced non-finite logits"
    );
    assert_eq!(
        argmax(&lg_full),
        argmax(&lg_reuse),
        "reuse changed the predicted token"
    );
    assert!(
        worst / scale.max(1e-9) < 5e-3,
        "reused KV diverged too far (norm {:.3e}) — that is wrong KV, not reordering",
        worst / scale.max(1e-9)
    );
}

/// DIVERGENCE is the real correctness risk, not extension. A prompt that shares a prefix and
/// then differs leaves STALE KV in the rings beyond the shared point. Reuse must overwrite it
/// and must never read past the new prompt's length.
///
/// Also covers the shrinking case (new prompt SHORTER than what is resident), where the ring
/// still holds a longer sequence than the session will use.
#[test]
#[ignore]
fn reuse_handles_divergent_and_shorter_prompts() {
    let Ok(p) = std::env::var("DS4_QWEN_GGUF") else {
        eprintln!("SKIP");
        return;
    };
    let path = std::path::PathBuf::from(
        p.strip_prefix("~/")
            .map(|r| format!("{}/{r}", std::env::var("HOME").unwrap()))
            .unwrap_or(p),
    );
    if !path.is_file() {
        eprintln!("SKIP");
        return;
    }
    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let runner = QwenDecodeRunner::open(&path, 16384).expect("runner");

    let base = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting the amplitude rose as temperature fell. "
        .repeat(160);
    let long_tail = "Subsequent testing attributed the oscillation to a worn coupling. ".repeat(40);
    let diff_tail =
        "Regional distribution figures showed an uneven quarterly pattern instead. ".repeat(8);

    let resident: Vec<i32> = vocab
        .encode(&(base.clone() + &long_tail))
        .into_iter()
        .map(|t| t as i32)
        .collect();
    // DIVERGENT: same base, different continuation, and SHORTER than what is resident.
    let divergent: Vec<i32> = vocab
        .encode(&(base.clone() + &diff_tail))
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let lcp = resident
        .iter()
        .zip(&divergent)
        .take_while(|(x, y)| x == y)
        .count();
    println!(
        "\nresident={} tok  divergent={} tok  shared={}  (divergent is {} than resident)",
        resident.len(),
        divergent.len(),
        lcp,
        if divergent.len() < resident.len() {
            "SHORTER"
        } else {
            "longer"
        }
    );
    assert!(
        lcp > 256 && divergent.len() < resident.len(),
        "need a shorter divergent prompt"
    );

    let run = |toks: &[i32], reuse: bool| -> Vec<f32> {
        if reuse {
            std::env::set_var("DS4_KV_REUSE", "1");
        } else {
            std::env::remove_var("DS4_KV_REUSE");
        }
        let mut s = QwenDecodeSession::new(&runner);
        s.prefill(toks).expect("prefill");
        s.logits().to_vec()
    };

    let reference = run(&divergent, false); // full prefill, nothing reused
    let _ = run(&resident, false); // make the LONGER sequence resident
    std::env::set_var("DS4_KV_REUSE_PROF", "1");
    let reused = run(&divergent, true); // now reuse across the divergence
    std::env::remove_var("DS4_KV_REUSE_PROF");
    std::env::remove_var("DS4_KV_REUSE");

    let ndiff = reference
        .iter()
        .zip(&reused)
        .filter(|(x, y)| x != y)
        .count();
    let worst = reference
        .iter()
        .zip(&reused)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    println!(
        "argmax ref={} reuse={}  differing {ndiff}/{}  max|Δ|={worst:.3e}",
        argmax(&reference),
        argmax(&reused),
        reference.len()
    );
    assert!(
        reused.iter().all(|v| v.is_finite()),
        "non-finite after divergent reuse"
    );
    assert_eq!(
        argmax(&reference),
        argmax(&reused),
        "divergent reuse changed the prediction — stale KV beyond the shared prefix"
    );
    assert_eq!(
        ndiff, 0,
        "divergent reuse is not bit-identical (max|Δ|={worst:.3e})"
    );
}

/// Where does a near-total-cache-hit request actually spend its time? With 2679 of 2680 tokens
/// reused we still took 505 ms server-side while llama.cpp took 19 ms, so the cost is fixed
/// per-request overhead, not prefill. This times the pieces.
#[test]
#[ignore]
fn per_request_fixed_cost() {
    let Ok(p) = std::env::var("DS4_QWEN_GGUF") else {
        eprintln!("SKIP");
        return;
    };
    let path = std::path::PathBuf::from(
        p.strip_prefix("~/")
            .map(|r| format!("{}/{r}", std::env::var("HOME").unwrap()))
            .unwrap_or(p),
    );
    if !path.is_file() {
        eprintln!("SKIP");
        return;
    }
    let g = GgufFile::open(&path).expect("gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let runner = QwenDecodeRunner::open(&path, 16384).expect("runner");
    let text = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift. "
        .repeat(150);

    // session construction alone (this is where QwenKvCache::new allocates)
    let mut t = Vec::new();
    for _ in 0..12 {
        let t0 = std::time::Instant::now();
        let s = QwenDecodeSession::new(&runner);
        t.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&s);
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "\nQwenDecodeSession::new  min {:.1} ms  median {:.1} ms",
        t[0], t[6]
    );

    // tokenization of the whole prompt
    let mut t2 = Vec::new();
    for _ in 0..12 {
        let t0 = std::time::Instant::now();
        let toks = vocab.encode(&text);
        t2.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(toks);
    }
    t2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let toks: Vec<i32> = vocab.encode(&text).into_iter().map(|x| x as i32).collect();
    println!(
        "tokenize {} tok         min {:.1} ms  median {:.1} ms",
        toks.len(),
        t2[0],
        t2[6]
    );

    // full-cache-hit prefill: everything resident but the last token
    std::env::set_var("DS4_KV_REUSE", "1");
    {
        let mut s = QwenDecodeSession::new(&runner);
        s.prefill(&toks).expect("seed");
    }
    let mut t3 = Vec::new();
    for _ in 0..8 {
        let mut s = QwenDecodeSession::new(&runner);
        let t0 = std::time::Instant::now();
        s.prefill(&toks).expect("prefill");
        t3.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    t3.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "prefill (1 tok, cached) min {:.1} ms  median {:.1} ms",
        t3[0], t3[4]
    );

    // Steady-state decode at this context, for comparison: if a single cached-prefill token
    // costs about what a decode token costs, the "fixed overhead" is really just decode speed
    // at 2400 context, and the short-suffix path cannot beat it.
    {
        let mut s = QwenDecodeSession::new(&runner);
        s.prefill(&toks).expect("prefill");
        let mut td = Vec::new();
        let mut tok = 100i32;
        for _ in 0..8 {
            let t0 = std::time::Instant::now();
            s.step(tok).expect("step");
            td.push(t0.elapsed().as_secs_f64() * 1e3);
            tok = 101;
        }
        td.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "decode step @2400ctx    min {:.1} ms  median {:.1} ms  => {:.1} tok/s",
            td[0],
            td[4],
            1000.0 / td[4]
        );
    }

    // Same thing with the per-chunk profiler on: splits GPU-busy from CPU encode/submit.
    std::env::set_var("DS4_QWEN_PREFILL_PROF", "1");
    {
        let mut s = QwenDecodeSession::new(&runner);
        s.prefill(&toks).expect("prof");
    }
    std::env::remove_var("DS4_QWEN_PREFILL_PROF");
    std::env::remove_var("DS4_KV_REUSE");
}
