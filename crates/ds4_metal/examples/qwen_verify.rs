// qwen_verify — on-box certification + timing harness for the Qwen-parity Phase 0/1 work.
//
//   DS4_GGUF=<path to a Q4_K Qwen gguf>   (required)
//   DS4_QWEN_FAST=verify   → prefill runs the fast-vs-slow decode coherence gate
//                            (prints [qwen-verify] max|Δ| + argmax match per token).
//   DS4_MATVEC_SIMD=1      → use the register-blocked simd_sum Q4_K matvec (Phase 1).
//
// Always: prefill a fixed prompt, then greedily decode N tokens and print decode tok/s
// (best-of-N by re-running the process). For a clean tok/s number run WITHOUT
// DS4_QWEN_FAST=verify (verify runs the slow path too and pollutes timing).
//
//   # coherence baseline (shipped kernel):   DS4_QWEN_FAST=verify DS4_GGUF=... cargo run --release --example qwen_verify -p ds4_metal
//   # coherence of the new kernel:           DS4_MATVEC_SIMD=1 DS4_QWEN_FAST=verify DS4_GGUF=... <same>
//   # speed baseline:                        DS4_GGUF=... <same>
//   # speed with the new kernel:             DS4_MATVEC_SIMD=1 DS4_GGUF=... <same>

use std::path::Path;
use std::time::Instant;

use ds4_metal::qwen_session::{QwenDecodeRunner, QwenDecodeSession};

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv {
                (i, x)
            } else {
                (bi, bv)
            }
        })
        .0
}

fn main() -> anyhow::Result<()> {
    let path = std::env::var("DS4_GGUF").expect("set DS4_GGUF to a Q4_K Qwen gguf");
    let n_decode: usize = std::env::var("DS4_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let plen: usize = std::env::var("DS4_PLEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(48);
    let ctx: u32 = std::env::var("DS4_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);

    eprintln!(
        "[qwen_verify] model={path}  DS4_QWEN_FAST={:?}  DS4_MATVEC_SIMD={:?}  N={n_decode}",
        std::env::var("DS4_QWEN_FAST").ok(),
        std::env::var("DS4_MATVEC_SIMD").ok(),
    );

    let runner = QwenDecodeRunner::open(Path::new(&path), ctx)?;
    let mut sess = QwenDecodeSession::new(&runner);

    // A prompt of `plen` arbitrary valid ids — the kernel + fast/slow compare are
    // token-content-agnostic; the point is identical inputs to both paths. Longer prompts
    // (DS4_PLEN) grow the decode-time attention scan (seq), where flash attention pays off.
    // DS4_PROMPT=<text> tokenizes real text via the GGUF tokenizer (so spec-decode
    // acceptance reflects real greedy continuation); else a synthetic `plen`-id prompt.
    let prompt: Vec<i32> = if let Ok(text) = std::env::var("DS4_PROMPT") {
        let vocab = ds4_engine::tokenizer::Vocab::from_gguf(runner.gguf().meta_gguf())
            .expect("DS4_PROMPT set but GGUF has no tokenizer");
        let ids: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
        eprintln!("[qwen_verify] DS4_PROMPT tokenized to {} tokens", ids.len());
        ids
    } else {
        (0..plen).map(|i| (i % 4000 + 1) as i32).collect()
    };

    // prefill (this is where DS4_QWEN_FAST=verify runs the coherence gate).
    let tp0 = Instant::now();
    sess.prefill(&prompt)?;
    let tp = tp0.elapsed().as_secs_f64();
    let mut tok = argmax(sess.logits()) as i32;
    eprintln!(
        "[qwen_verify] prefilled {} tokens in {tp:.3}s = {:.2} tok/s, first decoded argmax={tok}",
        prompt.len(),
        prompt.len() as f64 / tp
    );

    // Timed greedy decode of N tokens, split GPU-step vs CPU-argmax.
    let t0 = Instant::now();
    let mut step_us = 0.0f64;
    let mut argmax_us = 0.0f64;
    for _ in 0..n_decode {
        let a = Instant::now();
        sess.step(tok)?;
        step_us += a.elapsed().as_secs_f64() * 1e6;
        let b = Instant::now();
        tok = argmax(sess.logits()) as i32;
        argmax_us += b.elapsed().as_secs_f64() * 1e6;
    }
    let dt = t0.elapsed().as_secs_f64();
    {
        let (gpu_us, n) = ds4_metal::qwen_session::decode_gpu_us_avg();
        if n > 0 {
            let wall_us = step_us / n_decode as f64;
            eprintln!("[qwen_verify] GPU-busy={:.0}us/tok  wall-step={:.0}us/tok  gpu_frac={:.1}%  (n={})",
                gpu_us, wall_us, gpu_us/wall_us*100.0, n);
        }
    }
    eprintln!("[qwen_verify] per-token: step(commit+wait+readback)={:.0}us  cpu_argmax={:.0}us  argmax_frac={:.1}%",
        step_us/n_decode as f64, argmax_us/n_decode as f64,
        argmax_us/(step_us+argmax_us)*100.0);
    let toks_per_s = n_decode as f64 / dt;
    eprintln!(
        "[qwen_verify] decoded {n_decode} tokens in {dt:.3}s = {toks_per_s:.2} tok/s  (last argmax={tok})"
    );
    let (ncp, ncp_b, nmc, nmc_b) = runner.weight_residency_audit();
    eprintln!(
        "[qwen_verify] weight residency: no_copy={ncp} ({:.2} GB) memcpy={nmc} ({:.2} GB)",
        ncp_b as f64 / 1e9,
        nmc_b as f64 / 1e9
    );
    println!("{toks_per_s:.2}");
    Ok(())
}
