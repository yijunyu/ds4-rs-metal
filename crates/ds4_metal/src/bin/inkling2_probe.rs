//! Probe the Inkling-2 loader (campaign milestone M1) and the reference graph
//! (M2/M3): the full-pass forward and the one-token-at-a-time session.
//!
//! Prints the shape, vocabulary, and tensor totals the loader accepts, and
//! refuses a partial shard set. `--forward` runs the full-pass graph over the
//! given token ids; `--session` runs the same graph one token at a time with
//! the KV cache and convolution histories, and can greedily decode further.
//! No GPU is touched.
//!
//! usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]
//!        [--meta PREFIX] [--forward --tokens ID[,ID...]]
//!        [--session --tokens ID[,ID...] [--steps N]] [--top N] [--logits-out PATH]
//! exit 0 = opened; 2 = refused (the message says why).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!(
        "usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N] [--meta PREFIX] \
         [--forward --tokens ID[,ID...]] [--session --tokens ID[,ID...] [--steps N]] \
         [--top N] [--logits-out PATH]"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut path: Option<PathBuf> = None;
    let mut expect_bytes: Option<u64> = None;
    let mut meta_prefix: Option<String> = None;
    let mut forward = false;
    let mut session = false;
    let mut steps: usize = 0;
    let mut expert_cache: usize = 8;
    let mut tokens: Option<Vec<u32>> = None;
    let mut top: usize = 5;
    let mut logits_out: Option<PathBuf> = None;
    let mut expert_trace_out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--forward" => forward = true,
            "--session" => session = true,
            "--steps" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => steps = n,
                None => {
                    eprintln!("--steps needs a count");
                    return usage();
                }
            },
            "--expert-cache" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => expert_cache = n,
                None => {
                    eprintln!("--expert-cache needs a slot count");
                    return usage();
                }
            },
            "--tokens" => match args.next() {
                Some(list) => match list
                    .split(',')
                    .map(|v| v.trim().parse::<u32>())
                    .collect::<Result<Vec<u32>, _>>()
                {
                    Ok(v) if !v.is_empty() => tokens = Some(v),
                    _ => {
                        eprintln!("--tokens needs a comma-separated list of token ids");
                        return usage();
                    }
                },
                None => {
                    eprintln!("--tokens needs a comma-separated list of token ids");
                    return usage();
                }
            },
            "--top" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(n) => top = n,
                None => {
                    eprintln!("--top needs a count");
                    return usage();
                }
            },
            "--logits-out" => match args.next() {
                Some(p) => logits_out = Some(PathBuf::from(p)),
                None => {
                    eprintln!("--logits-out needs a path");
                    return usage();
                }
            },
            "--expert-trace" => match args.next() {
                Some(p) => expert_trace_out = Some(PathBuf::from(p)),
                None => {
                    eprintln!("--expert-trace needs a path");
                    return usage();
                }
            },
            "--expect-bytes" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(n) => expect_bytes = Some(n),
                None => {
                    eprintln!("--expect-bytes needs a byte count");
                    return usage();
                }
            },
            "--meta" => match args.next() {
                Some(p) => meta_prefix = Some(p),
                None => {
                    eprintln!("--meta needs a key prefix");
                    return usage();
                }
            },
            "-h" | "--help" => {
                println!("{}", usage_text());
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag {other}");
                return usage();
            }
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => {
                eprintln!("unexpected argument {other}");
                return usage();
            }
        }
    }
    let Some(path) = path else {
        return usage();
    };
    if forward && session {
        eprintln!("--forward and --session are exclusive");
        return usage();
    }
    if steps > 0 && !session {
        eprintln!("--steps needs --session");
        return usage();
    }
    if expert_trace_out.is_some() && !session {
        eprintln!("--expert-trace needs --session");
        return usage();
    }

    let model = match ds4_metal::inkling2::InklingModel::open(&path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("refused: {e:#}");
            return ExitCode::from(2);
        }
    };
    if let Some(want) = expect_bytes {
        if model.shard_bytes() != want {
            eprintln!(
                "refused: shard bytes {} != expected {want}",
                model.shard_bytes()
            );
            return ExitCode::from(2);
        }
    }

    let s = model.shape();
    println!("model      {}", path.display());
    println!("arch       {}", ds4_metal::inkling2::ARCH);
    println!(
        "shards     {} ({} B)",
        model.shards().paths().len(),
        model.shard_bytes()
    );
    println!(
        "layers     {} ({} sliding-window, {} global)",
        s.n_layer,
        s.n_swa_layers(),
        s.n_global_layers()
    );
    println!(
        "experts    {} routed, {} used per token, expert ffn {}",
        s.n_expert, s.n_expert_used, s.d_expert_ff
    );
    println!(
        "expertread {} B per token at zero cache hits",
        expert_bytes_per_token(&model, s.n_expert_used as u64)
    );
    println!(
        "attention  {}-head / {}-kv at {}x{}, window {}",
        s.n_head, s.n_head_kv, s.key_len, s.value_len, s.sliding_window
    );
    println!(
        "hidden     embedding {}, ffn {}, rms eps {:e}",
        s.d_embd, s.d_ff, s.rms_eps
    );
    println!(
        "vocab      {} ids, lm-head width {} ({} reserved)",
        model.vocab().n_vocab(),
        s.vocab_size,
        s.vocab_size as i64 - s.unpadded_vocab_size as i64
    );
    println!("tensors    {}", model.n_tensors());
    if let Some(prefix) = meta_prefix {
        let g = model.shards().meta_gguf();
        let mut rows: Vec<&(String, ds4_engine::gguf::MetaValue)> =
            g.meta.iter().filter(|(k, _)| k.starts_with(&prefix)).collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, v) in rows {
            println!("meta       {k} = {v:?}");
        }
    }
    if forward {
        let Some(ids) = tokens.as_ref() else {
            eprintln!("--forward needs --tokens");
            return usage();
        };
        let fw = ds4_metal::inkling2_forward::InklingRef::new(&model);
        let t0 = std::time::Instant::now();
        let logits = match fw.forward(ids) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("forward failed: {e:#}");
                return ExitCode::from(1);
            }
        };
        let dt = t0.elapsed();
        println!(
            "forward    {} token(s), {:.3} s, {} B of weights touched",
            ids.len(),
            dt.as_secs_f64(),
            fw.bytes_read()
        );
        print_top(&logits, top);
        if let Some(p) = &logits_out {
            if let Err(e) = save_logits(p, &logits) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
    }
    if session {
        let Some(ids) = tokens.as_ref() else {
            eprintln!("--session needs --tokens");
            return usage();
        };
        let fw = ds4_metal::inkling2_forward::InklingRef::new(&model);
        let mut sess = fw.session();
        sess.set_expert_cache(expert_cache);
        let mut last: Vec<f32> = Vec::new();
        let mut prev_bytes = 0u64;
        for (i, &t) in ids.iter().enumerate() {
            let t0 = std::time::Instant::now();
            last = match sess.decode(t) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("session prefill failed: {e:#}");
                    return ExitCode::from(1);
                }
            };
            let dt = t0.elapsed();
            let bytes = sess.bytes_read();
            println!(
                "prefill    {i}: token {t}, argmax {}, {:.3} s, {} B (+{})",
                argmax(&last),
                dt.as_secs_f64(),
                bytes,
                bytes - prev_bytes
            );
            prev_bytes = bytes;
        }
        for step in 0..steps {
            let next = argmax(&last) as u32;
            let t0 = std::time::Instant::now();
            last = match sess.decode(next) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("session decode failed: {e:#}");
                    return ExitCode::from(1);
                }
            };
            let dt = t0.elapsed();
            let bytes = sess.bytes_read();
            println!(
                "decode     {step}: token {next}, argmax {}, {:.3} s, {} B (+{})",
                argmax(&last),
                dt.as_secs_f64(),
                bytes,
                bytes - prev_bytes
            );
            prev_bytes = bytes;
        }
        println!(
            "session    {} prefill + {} decode, pos {}",
            ids.len(),
            steps,
            sess.pos()
        );
        print_top(&last, top);
        if let Some(p) = &logits_out {
            if let Err(e) = save_logits(p, &last) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
        if let Some(p) = &expert_trace_out {
            if let Err(e) = write_trace(p, sess.expert_trace()) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
        }
    }
    println!("ok");
    ExitCode::SUCCESS
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn print_top(logits: &[f32], top: usize) {
    if logits.is_empty() {
        return;
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    println!("token      {}", order[0]);
    for (rank, &i) in order.iter().take(top).enumerate() {
        println!("top        {rank}: id {i}, logit {:.6}", logits[i]);
    }
}

fn save_logits(p: &Path, logits: &[f32]) -> Result<(), String> {
    use std::io::Write;
    let mut f = std::fs::File::create(p).map_err(|e| format!("creating {}: {e}", p.display()))?;
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes)
        .map_err(|e| format!("writing {}: {e}", p.display()))?;
    println!("logits     {} floats -> {}", logits.len(), p.display());
    Ok(())
}

/// `pos layer id...`, one line per layer per token, in decode order.
fn write_trace(p: &Path, trace: &[(usize, usize, Vec<usize>)]) -> Result<(), String> {
    use std::io::Write;
    let mut f = std::fs::File::create(p).map_err(|e| format!("creating {}: {e}", p.display()))?;
    for (pos, il, ids) in trace {
        write!(f, "{pos} {il}").map_err(|e| format!("writing {}: {e}", p.display()))?;
        for id in ids {
            write!(f, " {id}").map_err(|e| format!("writing {}: {e}", p.display()))?;
        }
        writeln!(f).map_err(|e| format!("writing {}: {e}", p.display()))?;
    }
    println!("trace      {} rows -> {}", trace.len(), p.display());
    Ok(())
}

/// The expert bytes one token reads at zero cache hits: `used` experts per
/// layer, gate/up plus down, with each layer's own quantisation.
fn expert_bytes_per_token(model: &ds4_metal::inkling2::InklingModel, used: u64) -> u64 {
    let mut total = 0u64;
    for il in 0..model.shape().n_layer as usize {
        for suffix in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"] {
            let name = format!("blk.{il}.{suffix}");
            if let Some(h) = model.shards().handle(&name) {
                let ne = h.dims.get(2).copied().unwrap_or(1).max(1);
                total += (h.byte_size / ne) * used;
            }
        }
    }
    total
}

fn usage_text() -> String {
    "inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]\n\
     \n\
     Resolves a split GGUF set, reads the `inkling2.*` shape, builds the\n\
     vocabulary from shard 0, and checks every tensor the shape requires.\n\
     Prints the totals and exits 0; a partial or malformed set exits 2.\n\
     --forward runs the full-pass graph over --tokens; --session runs it one\n\
     token at a time and decodes --steps greedy tokens. No GPU is touched."
        .to_string()
}
