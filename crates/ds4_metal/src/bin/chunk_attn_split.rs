// Chunk-prefill ATTENTION-vs-MoE splitter. Extends chunk_race_probe: for each
// layer it reports BOTH the layer-input residual divergence (chunk vs per-token,
// = full prior-layer output) AND the attention-output divergence (pre-FFN). At the
// first VALID (Phase-B, layer >= n_hash) diverging layer:
//   - attn already diverged  => the bug is in that layer's ATTENTION assembly
//   - attn matched, input didn't => the bug is in that layer's MoE / FFN
//
// The hash-routed prefix (layer < n_hash) is run per-token in the chunk driver's
// Phase A and does NOT populate the +2M/+8M chunk capture buffers — those rows are
// STALE and printed only for reference (flagged "phaseA-stale"). This is exactly
// why the earlier residual probe's "L1=0.795" needs n_hash to interpret: if
// n_hash>=2, L1/L2 were stale-buffer artifacts and the real first divergence is at
// L{n_hash}.
//
//   DS4_GGUF=... cargo run --release --bin chunk_attn_split
use std::path::Path;

use ds4_engine::gguf::GgufFile;
use ds4_engine::tokenizer::Vocab;
use ds4_metal::decode_runner::DecodeRunner;

fn main() -> anyhow::Result<()> {
    // Force commit_every=1 up front: the upstream chunk driver auto-sets ce=2 for
    // K<=3000, which is the known-corrupt path that fakes a run-to-run race.
    if std::env::var("DS4_CHUNK_COMMIT_EVERY").is_err() {
        std::env::set_var("DS4_CHUNK_COMMIT_EVERY", "1");
    }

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
    // DS4_ASPLIT_SECTIONS=N: fewer sections → shorter prompt. N=2 (~120 tok) puts
    // target_pos < raw_cap=128 so the SWA window = whole prompt (no ring-wrap/eviction)
    // — if heads MATCHES there but diverges at 12 sections, the bug is the >raw_cap
    // windowed-KV assembly (batched rope / ring gather), not the flash math.
    let n_sec: usize = std::env::var("DS4_ASPLIT_SECTIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    // DS4_PROBE_PROMPT=file: use a NATURAL prompt (where free-gen actually degenerates)
    // instead of the repetitive section text — repetitive prompts can mask the hidden-
    // state corruption (a primed argmax survives it), exactly as the needle test did.
    let text = if let Ok(pp) = std::env::var("DS4_PROBE_PROMPT") {
        std::fs::read_to_string(&pp)?
    } else {
        let mut t = String::from("You are a careful technical writer. Read and summarize.\n\n");
        for i in 0..n_sec {
            t.push_str(&format!("Section {}. ", i + 1));
            t.push_str(para);
            t.push('\n');
        }
        t
    };
    let toks: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
    eprintln!("[probe] prompt tokens = {}", toks.len());
    anyhow::ensure!(toks.len() > 8, "prompt too short");

    let raw_cap: u32 = std::env::var("DS4_RAW_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let runner = DecodeRunner::open(Path::new(&model), raw_cap)?;
    let target_pos = toks.len() - 2;
    eprintln!("[probe] raw_cap={raw_cap} target_pos={target_pos} commit_every=1 (forced)");

    // rows: (l, in_cos, _, _, _, attn_cos, phase_b). CORRECTED: L0..L2 also go through
    // the K-batched chunk_layer here (the per-token Phase A does not run), so +2M(input)
    // and +8M(attn) are valid for ALL layers vs the per-token reference — no off-by-one.
    let (n_hash, rows) = runner.attn_split_probe(&toks, target_pos)?;
    eprintln!(
        "[probe] n_hash={n_hash} (informational) — all layers processed by the K-batched \
               chunk_layer; input(+2M) and attn(+8M) valid for every layer at row target_pos."
    );

    let fmt = |c: f64| {
        if c.is_finite() {
            format!("{c:>8.5}")
        } else {
            format!("{:>8}", "-")
        }
    };
    eprintln!("  L | input    | q_post   | KV       | heads    | attn     (q_post=POST-rope query chunk+12M vs ref+5M; heads=flash out)");
    for &(l, in_cos, kv, qh, hd, at, _) in &rows {
        let m = if in_cos.is_finite() && in_cos < 0.99 {
            " <=="
        } else {
            ""
        };
        eprintln!(
            "{:>3} | {} | {} | {} | {} | {}{}",
            l,
            fmt(in_cos),
            fmt(qh),
            fmt(kv),
            fmt(hd),
            fmt(at),
            m
        );
    }
    eprintln!("---");
    // input_cos[L] = layer (L-1)'s OUTPUT. First L whose input diverges ⇒ ORIGIN = L-1
    // (its input clean). Split L-1's attention: q_heads(+10M) → heads(+9M) → attn(+8M).
    let d = |c: f64| c.is_finite() && c < 0.99;
    let first_in = rows
        .iter()
        .find(|r| r.1.is_finite() && r.1 < 0.9999)
        .map(|r| r.0);
    match first_in {
        Some(ld) if ld >= 1 => {
            let o = ld - 1;
            let (_, in_o, kv, qh, hd, at, _) = rows[o];
            eprintln!("First diverging INPUT at L{ld} (input={:.4}) ⇒ ORIGIN = L{o} output (L{o} input clean cos={in_o:.4}).", rows[ld].1);
            if d(at) {
                // The output diverges — walk the attention pipeline: q_pre → KV → heads → attn.
                if qh.is_finite() && d(qh) {
                    eprintln!("  L{o}: POST-rope query diverges (q_post={qh:.4}) — and PRE-rope was 1.0 — ⇒ bug is in the K-batched QUERY ROPE (rope_tail_q_heads_in_place_k, single_buffer_encoder.rs:1814) at high abs-position.");
                } else if kv.is_finite() && d(kv) {
                    eprintln!("  L{o}: query OK ({qh:.4}) but the ROPED KV diverges (KV={kv:.4}) ⇒ bug is in the K-batched KV assembly / SWA-window (kv_normed_rotated_k: qkv_kv chain / kv rms / kv rope in encode_layer_attn_half_k).");
                } else if hd.is_finite() && d(hd) {
                    eprintln!("  L{o}: query+KV MATCH (q_pre={qh:.4}, KV={kv:.4}) but heads (flash OUTPUT) diverges ({hd:.4}) ⇒ same Q+KV, different flash ⇒ bug is the K-batched FLASH KERNEL itself (chunk_attn_core_*).");
                } else if hd.is_finite() {
                    eprintln!("  L{o}: q_heads+heads MATCH ({qh:.4}/{hd:.4}) but attn diverges ({at:.4}) ⇒ bug is in the OUTPUT PROJECTION (encode_attn_output_matmuls_q8_k).");
                } else {
                    eprintln!("  L{o} attn diverges ({at:.4}); q_heads/heads unavailable (+9M/+10M not written?) — inspect table.");
                }
            } else if at.is_finite() {
                eprintln!("  L{o} attention MATCHES (attn={at:.4}) but its output diverged ⇒ bug is in L{o}'s MoE / FFN.");
            } else {
                eprintln!("  L{o} attn unavailable — inspect the table.");
            }
        }
        Some(ld) => {
            eprintln!("First divergence at L{ld} input (unexpected: L0 input is the embedding).")
        }
        None => eprintln!("No input divergence — chunk faithful in this config."),
    }
    Ok(())
}
