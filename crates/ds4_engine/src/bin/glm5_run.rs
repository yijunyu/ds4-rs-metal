//! GLM-5.2 streaming runner (Phase 1b). Opens the real multi-shard unsloth
//! GGUF, builds the config from its header, and greedily generates from a
//! prompt — streaming weights from SSD (mmap + on-demand dequant).
//!
//! Usage:
//!   glm5_run <first-shard.gguf> [--tokens t0,t1,…] [--prompt "text"] [--n N]
//!            [--indexer-freq F] [--verbose]
//!
//! `--tokens` takes a comma-separated token-id list (authoritative ids from
//! `llama-tokenize`, for exact parity vs llama.cpp). `--prompt` falls back to
//! the in-crate BPE encoder. Output: the generated token ids + decoded text.

use std::path::Path;

use ds4_engine::glm5_ref::DefaultsGlm5;
use ds4_engine::glm5_stream::{forward_last_logits, generate_greedy, ShardedGguf};
use ds4_engine::tokenizer::Vocab;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let shard = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: glm5_run <first-shard.gguf> [opts]"))?;
    let mut tokens_arg: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut n_new = 32usize;
    let mut indexer_freq: Option<usize> = None;
    let mut verbose = false;
    let mut dump_logits = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tokens" => tokens_arg = args.next(),
            "--prompt" => prompt = args.next(),
            "--n" => n_new = args.next().unwrap().parse()?,
            "--indexer-freq" => indexer_freq = Some(args.next().unwrap().parse()?),
            "--verbose" => verbose = true,
            "--dump-logits" => dump_logits = true,
            other => anyhow::bail!("unknown arg: {other}"),
        }
    }

    eprintln!("[glm5_run] opening sharded GGUF: {shard}");
    let g = ShardedGguf::open(Path::new(&shard))?;
    eprintln!("[glm5_run] tensors: {}", g.n_tensors());

    let mut cfg = DefaultsGlm5::from_gguf(g.meta_gguf())?;
    // shard-0 has no tensor-info; correct qk_nope from the real attn_k_b tensor.
    g.fixup_config(&mut cfg);
    if let Some(f) = indexer_freq {
        cfg = cfg.with_indexer_schedule(f);
    }
    eprintln!(
        "[glm5_run] cfg: layers={} hidden={} heads={} experts={}/{} index_topk={} theta={}",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_experts_per_tok,
        cfg.n_routed_experts,
        cfg.index_topk,
        cfg.rope_theta,
    );

    // tokenize
    let vocab = Vocab::from_gguf(g.meta_gguf()).ok();
    let tokens: Vec<usize> = if let Some(ts) = tokens_arg {
        ts.split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<usize>())
            .collect::<Result<_, _>>()?
    } else if let Some(p) = prompt {
        let v = vocab
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no tokenizer in GGUF; pass --tokens"))?;
        v.encode(&p).into_iter().map(|t| t as usize).collect()
    } else {
        anyhow::bail!("need --tokens or --prompt");
    };
    eprintln!("[glm5_run] prompt tokens ({}): {:?}", tokens.len(), tokens);

    if dump_logits {
        let logits = forward_last_logits(&tokens, &cfg, &g, verbose)?;
        // top-10 argmax for parity inspection
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        eprintln!("[glm5_run] top-10 next-token logits:");
        for &i in idx.iter().take(10) {
            let tokstr = vocab
                .as_ref()
                .map(|v| String::from_utf8_lossy(&v.token_bytes(i as u32)).to_string())
                .unwrap_or_default();
            eprintln!("  id={i:6} logit={:.4}  {:?}", logits[i], tokstr);
        }
        return Ok(());
    }

    let t0 = std::time::Instant::now();
    let gen = generate_greedy(&tokens, n_new, &cfg, &g, verbose)?;
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "[glm5_run] generated {} tokens in {:.1}s ({:.3} tok/s)",
        gen.len(),
        dt,
        gen.len() as f64 / dt
    );
    println!("GEN_IDS: {gen:?}");
    if let Some(v) = vocab.as_ref() {
        let text: String = gen
            .iter()
            .map(|&id| String::from_utf8_lossy(&v.token_bytes(id as u32)).to_string())
            .collect();
        println!("GEN_TEXT: {text}");
    }
    Ok(())
}
