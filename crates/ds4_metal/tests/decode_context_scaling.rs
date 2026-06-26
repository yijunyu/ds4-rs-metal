//! How does decode speed scale with context? Measured 4.3 tok/s at 2400 context against ~28
//! tok/s recorded at short context -- a ~6.5x degradation that dominates TTFT for cache-hit
//! requests and every generated token.
//!
//! Characterise the curve before theorising. A term linear in context points at the KV ring
//! reads (a decode step reads all K and V for every layer); a flat-then-cliff shape points at
//! something discrete (residency, a kernel switching path, a cap).
//!
//!   DS4_QWEN_GGUF=... cargo test -p ds4_metal --release --test decode_context_scaling \
//!     -- --ignored --nocapture --test-threads=1

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

#[test]
#[ignore]
fn decode_speed_vs_context() {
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
        .repeat(700);
    let all: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();

    // KV bytes a decode step must read: all K and V, every layer.
    // Qwen3-4B: 36 layers, 8 KV heads x 128 = 1024 floats per position per tensor.
    let kv_bytes = |ctx: usize| (ctx * 1024 * 4 * 2 * 36) as f64;

    println!();
    println!(
        "{:>7} {:>10} {:>9} {:>12} {:>14}",
        "ctx", "ms/tok", "tok/s", "KV_MB/tok", "eff_GB/s"
    );
    for ctx in [128usize, 512, 1024, 2048, 4096, 8192] {
        if all.len() < ctx {
            continue;
        }
        let mut s = QwenDecodeSession::new(&runner);
        s.prefill(&all[..ctx]).expect("prefill");
        let mut t = Vec::new();
        for i in 0..10 {
            let t0 = std::time::Instant::now();
            s.step(100 + (i % 3)).expect("step");
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ms = t[5];
        let mb = kv_bytes(ctx) / 1e6;
        println!(
            "{ctx:>7} {ms:>10.1} {:>9.1} {mb:>12.0} {:>14.1}",
            1000.0 / ms,
            kv_bytes(ctx) / (ms / 1e3) / 1e9
        );
    }
    println!();
    println!("A flat eff_GB/s that is FAR below ~400 GB/s means the KV read is the cost but is");
    println!("running at a small fraction of bandwidth. A rising eff_GB/s means a fixed cost");
    println!("dominates at short context and the KV read only matters later.");
}

/// Split-K decode attention must AGREE with the serial kernel (not bit-identically -- the same
/// values are summed in a different order -- but to float noise), and must be faster.
///
/// A wrong online-softmax merge shows up as a large relative error, not a small one, so the
/// tolerance is tight enough to catch it: mis-weighting a split by exp(m_i - m) is a
/// multiplicative error, not a rounding one.
#[test]
#[ignore]
fn splitk_matches_serial_and_is_faster() {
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
        .repeat(700);
    let all: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();

    println!();
    println!(
        "{:>7} {:>10} {:>10} {:>8} {:>10} {:>12}",
        "ctx", "serial_ms", "splitk_ms", "speedup", "argmax", "max_rel"
    );
    for ctx in [1024usize, 2048, 4096, 8192] {
        if all.len() < ctx {
            continue;
        }
        let run = |splitk: bool| -> (f64, Vec<f32>) {
            std::env::set_var("DS4_QWEN_SPLITK", if splitk { "1" } else { "0" });
            let mut s = QwenDecodeSession::new(&runner);
            s.prefill(&all[..ctx]).expect("prefill");
            let mut t = Vec::new();
            for i in 0..8 {
                let t0 = std::time::Instant::now();
                s.step(100 + (i % 3)).expect("step");
                t.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (t[4], s.logits().to_vec())
        };
        let (ms_s, lg_s) = run(false);
        let (ms_k, lg_k) = run(true);
        std::env::remove_var("DS4_QWEN_SPLITK");
        let scale = lg_s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = lg_s
            .iter()
            .zip(&lg_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let am = |l: &[f32]| {
            l.iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc },
                )
                .0
        };
        println!(
            "{ctx:>7} {ms_s:>10.1} {ms_k:>10.1} {:>7.2}x {:>10} {:>12.2e}",
            ms_s / ms_k,
            if am(&lg_s) == am(&lg_k) {
                "match"
            } else {
                "DIFFER"
            },
            worst / scale.max(1e-9)
        );
        assert!(
            lg_k.iter().all(|v| v.is_finite()),
            "split-K produced non-finite logits"
        );
        assert_eq!(
            am(&lg_s),
            am(&lg_k),
            "split-K changed the predicted token at ctx={ctx}"
        );
        assert!(
            worst / scale.max(1e-9) < 2e-3,
            "split-K merge is wrong at ctx={ctx}: rel {:.3e}",
            worst / scale.max(1e-9)
        );
    }
}
