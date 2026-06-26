// Chunk-prefill RACE localizer: runs the SAME chunk prefill multiple times and
// reports per-layer run-to-run divergence of the captured layer-input residual.
// If any layer shows cos<1 run-to-run, the chunk incoherence is a nondeterministic
// RACE (a fixable bug), NOT deterministic fp32 drift. Deterministic => all cos==1.
//
//   DS4_GGUF=... DS4_FD_TRIALS=6 cargo run --release --bin chunk_race_probe
use std::path::Path;

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::decode_runner::DecodeRunner;

fn main() -> anyhow::Result<()> {
    let model = std::env::var("DS4_GGUF")
        .unwrap_or_else(|_| {
            // $HOME-relative: an author-absolute default resolves for
            // nobody else and leaks local layout into the public repo.
            format!(
                "{}/models/ds4flash-q2.gguf",
                std::env::var("HOME").unwrap_or_default()
            )
        });
    let gguf = GgufFile::open(Path::new(&model))?;
    let vocab = Vocab::from_gguf(&gguf)?;

    // ~700-token prompt (well above raw_cap=128 where chunk free-gen degenerates).
    let para = "DeepSeek-V4-Flash is a sparse mixture-of-experts transformer with multi-head latent attention, a sliding-window key-value cache, a compressor that summarizes distant context, and an indexer that selects the most relevant slots so long conversations stay affordable on consumer Apple silicon hardware. ";
    let mut text = String::from("You are a careful technical writer. Read and summarize.\n\n");
    for i in 0..12 {
        text.push_str(&format!("Section {}. ", i + 1));
        text.push_str(para);
        text.push('\n');
    }
    let toks: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
    eprintln!("[probe] prompt tokens = {}", toks.len());
    anyhow::ensure!(toks.len() > 8, "prompt too short");

    let raw_cap: u32 = std::env::var("DS4_RAW_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let runner = DecodeRunner::open(Path::new(&model), raw_cap)?;
    let target_pos = toks.len() - 2;
    eprintln!("[probe] raw_cap={raw_cap} target_pos={target_pos} (set DS4_FD_TRIALS to raise sample count)");

    // CHUNK vs PER-TOKEN per-layer residual comparison (structural divergence).
    let per_layer = runner.residual_divergence_probe(&toks, target_pos)?;

    let mut first: Option<(usize, f64, f32)> = None;
    for (l, cosv, maxd) in &per_layer {
        let tag = if *cosv < 0.99 { "  <== DIVERGES" } else { "" };
        eprintln!("[L{:>2}] cos={:.6}  maxΔ={:.4e}{}", l, cosv, maxd, tag);
        if *cosv < 0.9999 && first.is_none() {
            first = Some((*l, *cosv, *maxd));
        }
    }
    eprintln!("---");
    match first {
        Some((l, c, m)) => eprintln!(
            "CHUNK vs PER-TOKEN: first divergence at L{l} (cos={c:.6} maxΔ={m:.4e}). \
             If cos drops SHARPLY at one layer => STRUCTURAL bug (input assembly); \
             if it declines GRADUALLY from L0 => numeric drift."
        ),
        None => {
            eprintln!("CHUNK == PER-TOKEN: all layers cos≈1 — chunk is faithful in this config.")
        }
    }
    Ok(())
}
