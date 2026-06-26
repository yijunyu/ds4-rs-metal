//! GLM-5.2 **GPU-resident** streaming runner (Phase 2c). Opens the real
//! multi-shard unsloth GGUF (mmap SSD-stream + on-demand dequant on CPU) and
//! runs ONE forward whose entire compute mass executes on the Metal GPU via the
//! then prints the top-10 next-token logits for first-token
//! parity vs llama.cpp (target id 26046 " thirty" on the lighthouse needle).
//!
//! Usage:
//!   glm5_run_metal <first-shard.gguf> --tokens t0,t1,…   [--n N] [--verbose]
//!
//! On non-macOS this bin does not build (ds4_metal is macOS-gated for compute).

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("glm5_run_metal requires macOS (Metal).");
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use std::path::Path;

    use ds4_engine::glm5_ref::DefaultsGlm5;
    use ds4_engine::glm5_stream::ShardedGguf;
    use ds4_engine::tokenizer::Vocab;
    use ds4_metal::glm5_stream_metal::{forward_last_logits_metal, generate_greedy_kv_metal};
    use ds4_metal::MetalDispatcher;

    let mut args = std::env::args().skip(1);
    let shard = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: glm5_run_metal <first-shard.gguf> --tokens ids"))?;
    let mut tokens_arg: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut n_new = 0usize; // 0 = first-token logits only (--dump-logits style)
    let mut indexer_freq: Option<usize> = None;
    let mut verbose = false;
    let mut kv_decode = false; // --kv-decode: Phase 2d KV-cache decode loop.
    let mut prefill_front_check = false; // --prefill-front-check: batched-front bit-identity gate.
    let mut prefill_attn_check = false; // --prefill-attn-check: batched-attention bit-identity gate.
    let mut prefill_moe_check = false; // --prefill-moe-check: batched-MoE bit-identity gate.
    let mut prefill_full_check = false; // --prefill-full-check: end-to-end batched-prefill gate.
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tokens" => tokens_arg = args.next(),
            "--prompt" => prompt = args.next(),
            "--n" => n_new = args.next().unwrap().parse()?,
            "--indexer-freq" => indexer_freq = Some(args.next().unwrap().parse()?),
            "--kv-decode" => kv_decode = true,
            "--prefill-front-check" => prefill_front_check = true,
            "--prefill-attn-check" => prefill_attn_check = true,
            "--prefill-moe-check" => prefill_moe_check = true,
            "--prefill-full-check" => prefill_full_check = true,
            "--verbose" => verbose = true,
            other => anyhow::bail!("unknown arg: {other}"),
        }
    }

    eprintln!("[glm5_run_metal] opening sharded GGUF: {shard}");
    let g = ShardedGguf::open(Path::new(&shard))?;
    eprintln!("[glm5_run_metal] tensors: {}", g.n_tensors());

    let mut cfg = DefaultsGlm5::from_gguf(g.meta_gguf())?;
    g.fixup_config(&mut cfg);
    if let Some(f) = indexer_freq {
        cfg = cfg.with_indexer_schedule(f);
    }
    eprintln!(
        "[glm5_run_metal] cfg: layers={} hidden={} heads={} experts={}/{} index_topk={} theta={}",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_experts_per_tok,
        cfg.n_routed_experts,
        cfg.index_topk,
        cfg.rope_theta,
    );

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
    eprintln!(
        "[glm5_run_metal] prompt tokens ({}): {:?}",
        tokens.len(),
        tokens
    );

    eprintln!("[glm5_run_metal] initialising Metal …");
    let d = MetalDispatcher::new()?;

    if ds4_engine::env_flags::flag_enabled("DS4_PROBE_NOCOPY", false) {
        let (maxbuf, wss) = d.device_limits();
        println!(
            "device: max_buffer_length={:.1}GB  recommended_working_set={:.1}GB",
            maxbuf as f64 / 1e9,
            wss as f64 / 1e9
        );
        let name = ds4_engine::glm5_stream::gguf_name(10, "moe_gate_exps");
        if let Ok((bytes, tt, _)) = g.raw_handle(&name) {
            let page = 16384usize; // Apple Silicon page
            let p = bytes.as_ptr() as usize;
            let aligned = p & !(page - 1);
            let head = p - aligned;
            let wlen = bytes.len() + head;
            let got = d.try_wrap_no_copy(aligned as *const u8, wlen);
            println!(
                "wrap {name} ({tt:?}, {:.2}GB, off-in-page={head}): buffer len {:.2}GB {}",
                bytes.len() as f64 / 1e9,
                got as f64 / 1e9,
                if got as usize == wlen { "OK" } else { "FAIL" }
            );
        }
        return Ok(());
    }
    if ds4_engine::env_flags::flag_enabled("DS4_LIST_MTP", false) {
        for n in g.names_containing("blk.78.") {
            let h = g.handle(&n).unwrap();
            println!("MTP {n}  dims={:?} type={:?}", h.dims, h.ttype);
        }
        return Ok(());
    }
    if let Ok(ng) = std::env::var("DS4_MTP_ACCEPT") {
        let n_gen: usize = ng.parse().unwrap_or(16);
        let (a, t) =
            ds4_metal::glm5_stream_metal::mtp_accept_measure(&tokens, n_gen, &cfg, &g, &d)?;
        println!(
            "MTP_ACCEPT: {a}/{t} = {:.1}%",
            100.0 * a as f64 / t.max(1) as f64
        );
        return Ok(());
    }
    if prefill_front_check {
        let n = ds4_metal::glm5_stream_metal::prefill_front_parity_metal(&tokens, &cfg, &g, &d)?;
        println!("PREFILL_FRONT_MISMATCHES: {n}");
        return Ok(());
    }
    if prefill_attn_check {
        let n = ds4_metal::glm5_stream_metal::prefill_attn_parity_metal(&tokens, &cfg, &g, &d)?;
        println!("PREFILL_ATTN_MISMATCHES: {n}");
        return Ok(());
    }
    if prefill_moe_check {
        let n = ds4_metal::glm5_stream_metal::prefill_moe_parity_metal(&tokens, &cfg, &g, &d)?;
        println!("PREFILL_MOE_MISMATCHES: {n}");
        return Ok(());
    }
    if prefill_full_check {
        let n = ds4_metal::glm5_stream_metal::prefill_full_parity_metal(&tokens, &cfg, &g, &d)?;
        println!("PREFILL_FULL_MISMATCHES: {n}");
        return Ok(());
    }

    // model spot-check: prefill the prompt through the KV-cache
    // decode step (`decode_step_metal`) and report the running last-token argmax.
    // Each step streams ~202 GB from SSD (I/O-bound, ~29 min/tok like Step C), so
    // this is intended for a SHORT prompt slice; it proves the KV decode step runs
    // on the real 202 GB weights and stays coherent under streaming pressure.
    if kv_decode && n_new == 0 {
        use ds4_engine::glm5_stream::{n_transformer_layers, Glm5KvCache};
        use ds4_metal::glm5_stream_metal::{decode_step_metal, Glm5KvCacheGpu};
        let n_tr = n_transformer_layers(&cfg, &g);
        let mut cache = Glm5KvCache::new(n_tr);
        let mut gpu = Glm5KvCacheGpu::new(
            &d,
            n_tr,
            tokens.len(),
            cfg.kv_lora_rank,
            cfg.qk_rope_head_dim,
            cfg.index_head_dim,
            cfg.num_attention_heads,
            cfg.qk_nope_head_dim,
            cfg.v_head_dim,
        );
        let t0 = std::time::Instant::now();
        let mut last = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let ts = std::time::Instant::now();
            last = decode_step_metal(tok, &cfg, &g, &d, &mut cache, &mut gpu)?;
            let am = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(j, v)| (j, *v))
                .unwrap();
            let finite = last.iter().all(|v| v.is_finite());
            eprintln!(
                "[glm5_run_metal] kv-prefill {}/{} tok={tok} in {:.1}s argmax=({},{:.4}) finite={finite} n_pos={}",
                i + 1,
                tokens.len(),
                ts.elapsed().as_secs_f64(),
                am.0,
                am.1,
                cache.n_pos,
            );
        }
        eprintln!(
            "[glm5_run_metal] KV-cache prefill of {} tok in {:.1}s",
            tokens.len(),
            t0.elapsed().as_secs_f64()
        );
        let mut idx: Vec<usize> = (0..last.len()).collect();
        idx.sort_by(|&a, &b| last[b].partial_cmp(&last[a]).unwrap());
        eprintln!("[glm5_run_metal] top-5 next-token logits after KV prefill:");
        for &i in idx.iter().take(5) {
            let tokstr = vocab
                .as_ref()
                .map(|v| String::from_utf8_lossy(&v.token_bytes(i as u32)).to_string())
                .unwrap_or_default();
            eprintln!("  id={i:6} logit={:.4}  {:?}", last[i], tokstr);
        }
        println!("TOP1_ID: {}", idx[0]);
        return Ok(());
    }

    if n_new == 0 {
        let t0 = std::time::Instant::now();
        let logits = forward_last_logits_metal(&tokens, &cfg, &g, &d, verbose)?;
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("[glm5_run_metal] ONE GPU-resident forward in {dt:.1}s");
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        eprintln!("[glm5_run_metal] top-10 next-token logits (GPU-resident):");
        for &i in idx.iter().take(10) {
            let tokstr = vocab
                .as_ref()
                .map(|v| String::from_utf8_lossy(&v.token_bytes(i as u32)).to_string())
                .unwrap_or_default();
            eprintln!("  id={i:6} logit={:.4}  {:?}", logits[i], tokstr);
        }
        println!("TOP1_ID: {}", idx[0]);
        return Ok(());
    }

    // greedy generate n_new tokens.
    let generated = if kv_decode {
        // KV-cache decode loop (prefill once, then growing-cache steps).
        let t0 = std::time::Instant::now();
        let gen = generate_greedy_kv_metal(&tokens, n_new, &cfg, &g, &d, verbose)?;
        eprintln!(
            "[glm5_run_metal] KV-cache decode ({n_new} tok, prompt={}) in {:.1}s",
            tokens.len(),
            t0.elapsed().as_secs_f64()
        );
        gen
    } else {
        // Step C path: each step = one full GPU-resident recompute forward.
        let mut toks = tokens.clone();
        let mut gen = Vec::with_capacity(n_new);
        for step in 0..n_new {
            if verbose {
                eprintln!(
                    "[glm5_run_metal] gen step {step}/{n_new} ctx={}",
                    toks.len()
                );
            }
            let logits = forward_last_logits_metal(&toks, &cfg, &g, &d, false)?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            toks.push(next);
            gen.push(next);
        }
        gen
    };
    println!("GEN_IDS: {generated:?}");
    if let Some(v) = vocab.as_ref() {
        let text: String = generated
            .iter()
            .map(|&id| String::from_utf8_lossy(&v.token_bytes(id as u32)).to_string())
            .collect();
        println!("GEN_TEXT: {text}");
    }
    Ok(())
}
