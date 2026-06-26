//! Localize the mmar failure on the REAL model.
//!
//! `mmar` is byte-identical to `mma` in every synthetic test — shapes (incl. production
//! k=1024), 36 repeated dispatches in one command buffer, and input magnitudes to 100x — yet
//! the end-to-end fidelity gate fails badly. So the difference is something only the real
//! model exercises. This finds the SHORTEST prompt whose prefill logits diverge, which bounds
//! where to look.
//!
//!   DS4_QWEN_GGUF=... cargo test -p ds4_metal --release --test mmar_real_model_bisect \
//!     -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

fn logits_for(runner: &QwenDecodeRunner, toks: &[i32], mode: &str) -> Vec<f32> {
    std::env::set_var("DS4_QWEN_PREFILL_FLASH", mode);
    let mut s = QwenDecodeSession::new(runner);
    s.prefill(toks).expect("prefill");
    s.logits().to_vec()
}

#[test]
#[ignore]
fn find_shortest_diverging_prompt() {
    let Ok(p) = std::env::var("DS4_QWEN_GGUF") else {
        eprintln!("SKIP: DS4_QWEN_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(p.replace('~', &std::env::var("HOME").unwrap_or_default()));
    if !path.is_file() {
        eprintln!("SKIP: not a file");
        return;
    }
    let runner = QwenDecodeRunner::open(&path, 8192).expect("runner");
    println!();
    // CONTROL FIRST: the same mode twice. If this "diverges", the harness is at fault --
    // shared runner state, session reuse, or logits() not meaning what I assume -- and any
    // mma-vs-mmar reading off it is worthless.
    {
        let toks: Vec<i32> = (0..64usize)
            .map(|i| ((i * 37 + 11) % 30000) as i32)
            .collect();
        let a = logits_for(&runner, &toks, "mma");
        let b = logits_for(&runner, &toks, "mma");
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  CONTROL mma-vs-mma (n=64): max|Δ|={md:.4e}  {}",
            if md < 1e-6 {
                "harness sound"
            } else {
                "HARNESS BROKEN"
            }
        );
    }
    for n in [1usize, 2, 4, 8, 16, 31, 32, 33, 64, 128, 256, 300] {
        let toks: Vec<i32> = (0..n).map(|i| ((i * 37 + 11) % 30000) as i32).collect();
        let a = logits_for(&runner, &toks, "mma");
        let b = logits_for(&runner, &toks, "mmar");
        let mut md = 0.0f32;
        let mut scale = 0.0f32;
        for (x, y) in a.iter().zip(&b) {
            md = md.max((x - y).abs());
            scale = scale.max(x.abs());
        }
        let nonfinite = b.iter().filter(|v| !v.is_finite()).count();
        let norm = if scale > 0.0 { md / scale } else { 0.0 };
        let verdict = if nonfinite > 0 {
            "NON-FINITE"
        } else if norm > 1e-2 {
            "DIVERGES"
        } else {
            "ok"
        };
        println!("  n_tokens={n:4}  max|Δ|={md:11.4e}  norm={norm:9.2e}  nonfinite={nonfinite:6}  {verdict}");
    }
    std::env::remove_var("DS4_QWEN_PREFILL_FLASH");
}
