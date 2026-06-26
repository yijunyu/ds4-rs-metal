//! Like-for-like prefill throughput at the lengths `llama-bench -p N` reports.
//!
//! ⚠ COMPARE LIKE-FOR-LIKE. `llama-bench pp` is PURE prefill. Our server tok/s is TTFT
//! (tokenize + chat template + HTTP + first decode step), which is a DIFFERENT quantity — the
//! gap was misreported as 2.8x for a long time off exactly that mismatch. This measures the
//! wall time of `prefill()` alone, in-process, which is the same thing `pp` measures.
//!
//! Reports wall, not GPU-busy: once chunks are chained (DS4_QWEN_PREFILL_CHAIN) there is no
//! per-chunk GPU-busy to sum, and wall is the honest number anyway — it is what the user waits.
//!
//! Best-of-N, because this GPU is BIMODAL (~25% run-to-run spread); a single shot is not
//! evidence. Median is printed alongside so disagreement between them shows up as "no result".
//!
//!   DS4_QWEN_GGUF=~/models/Qwen3-4B-Q4_K_M.gguf \
//!     cargo test -p ds4_metal --release --test prefill_vs_llamacpp -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

#[test]
#[ignore]
fn prefill_tok_per_s_at_bench_lengths() {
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

    let text = "The maintenance crew documented an irregular vibration in the turbine housing \
                during the night shift, noting the amplitude rose as temperature fell. "
        .repeat(
            std::env::var("PP_REP")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(300),
        );
    let all: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();

    let lens: Vec<usize> = std::env::var("PP_LENS")
        .unwrap_or_else(|_| "512,2048,6144".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let n: usize = std::env::var("PP_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    assert!(
        all.len() >= *lens.iter().max().unwrap(),
        "corpus is {} tokens but the sweep needs {} — raise PP_REP",
        all.len(),
        lens.iter().max().unwrap()
    );

    // Warm: first prefill pays pipeline creation and the one-time Q6_K->f16 dequant.
    QwenDecodeSession::new(&runner)
        .prefill(&all[..512])
        .expect("warm");

    println!(
        "\n{:>8} {:>10} {:>10} {:>12}",
        "pp", "min_ms", "med_ms", "tok/s(min)"
    );
    for &len in &lens {
        let mut t = Vec::new();
        for _ in 0..n {
            let mut s = QwenDecodeSession::new(&runner);
            let t0 = std::time::Instant::now();
            s.prefill(&all[..len]).expect("prefill");
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{:>8} {:>10.1} {:>10.1} {:>12.0}",
            len,
            t[0],
            t[n / 2],
            len as f64 / (t[0] / 1e3)
        );
    }
}

/// Pad-to-64 vs pad-to-32 on a RAGGED tail chunk, interleaved.
///
/// mm64 needs rows%64. Rounding the tail up to 64 can add 32 rows, and 1.12x does not pay for
/// arbitrary extra work — at k32=96 it would be ~1.19x SLOWER. The session takes 64 only when
/// free (k64==k32) or when k32 > 320, so this measures a length where the guard says yes.
///
/// Lengths are chosen so the LAST chunk is ragged AND large: 1824 = 1024 + 800 (k32=800,
/// k64=832, +4% rows for a 1.12x kernel). Chunk is forced to 4096 for the single-chunk case so
/// the ragged chunk is 100% of the work rather than a minority of it — otherwise the effect is
/// diluted below this GPU's noise floor.
///
/// Also asserts BIT-IDENTITY: pad rows sit beyond n_pos and the LM head reads row k_real-1, so
/// changing how many pad rows exist must not move a single logit.
#[test]
#[ignore]
fn pad64_vs_pad32_on_ragged_tail() {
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
        .repeat(300);
    let all: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();

    let n: usize = std::env::var("PAD_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    // 800: single ragged chunk (k32=800 -> k64=832). 1824: one full 1024 chunk + an 800 tail.
    for (len, chunk) in [(800usize, "4096"), (1824usize, "1024")] {
        std::env::set_var("DS4_QWEN_PREFILL_CHUNK", chunk);
        let mut t = [Vec::new(), Vec::new()];
        let mut lg = [Vec::new(), Vec::new()];
        for _ in 0..n {
            for (i, on) in ["0", "1"].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_PREFILL_PAD64", on);
                let mut s = QwenDecodeSession::new(&runner);
                let t0 = std::time::Instant::now();
                s.prefill(&all[..len]).expect("prefill");
                t[i].push(t0.elapsed().as_secs_f64() * 1e3);
                lg[i] = s.logits().to_vec();
            }
        }
        let ndiff = lg[0].iter().zip(&lg[1]).filter(|(a, b)| a != b).count();
        for v in t.iter_mut() {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        }
        println!(
            "len={len} chunk={chunk}: pad32 {:.1} ms  pad64 {:.1} ms  {:.3}x (median {:.3}x)  \
             logits differing {ndiff}/{}",
            t[0][0],
            t[1][0],
            t[0][0] / t[1][0],
            t[0][n / 2] / t[1][n / 2],
            lg[0].len()
        );
        assert_eq!(
            ndiff, 0,
            "pad width changed the logits — pad rows must be inert"
        );
    }
    std::env::remove_var("DS4_QWEN_PREFILL_PAD64");
    std::env::remove_var("DS4_QWEN_PREFILL_CHUNK");
}
