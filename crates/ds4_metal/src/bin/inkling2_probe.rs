//! Probe the Inkling-2 loader (campaign milestone M1).
//!
//! Prints the shape, vocabulary, and tensor totals the loader accepts, and
//! refuses a partial shard set. This is the proof M1 asks for: the loader opens
//! the five-shard set and accounts for every tensor before any decode graph
//! exists. It never touches the GPU.
//!
//! usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]
//! exit 0 = opened; 2 = refused (the message says why).

use std::path::PathBuf;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!(
        "usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N] [--meta PREFIX] \
         [--forward --tokens ID[,ID...]] [--top N] [--logits-out PATH]"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut path: Option<PathBuf> = None;
    let mut expect_bytes: Option<u64> = None;
    let mut meta_prefix: Option<String> = None;
    let mut forward = false;
    let mut tokens: Option<Vec<u32>> = None;
    let mut top: usize = 5;
    let mut logits_out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--forward" => forward = true,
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
        let Some(ids) = tokens else {
            eprintln!("--forward needs --tokens");
            return usage();
        };
        let fw = ds4_metal::inkling2_forward::InklingRef::new(&model);
        let t0 = std::time::Instant::now();
        let logits = match fw.forward(&ids) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("forward failed: {e:#}");
                return ExitCode::from(1);
            }
        };
        let dt = t0.elapsed();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        println!(
            "forward    {} token(s), {:.3} s, {} B of weights touched",
            ids.len(),
            dt.as_secs_f64(),
            fw.bytes_read()
        );
        println!("token      {}", order[0]);
        for (rank, &i) in order.iter().take(top).enumerate() {
            println!("top        {rank}: id {i}, logit {:.6}", logits[i]);
        }
        if let Some(p) = logits_out {
            use std::io::Write;
            match std::fs::File::create(&p) {
                Ok(mut f) => {
                    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                    if let Err(e) = f.write_all(&bytes) {
                        eprintln!("writing {}: {e}", p.display());
                        return ExitCode::from(1);
                    }
                    println!("logits     {} floats -> {}", logits.len(), p.display());
                }
                Err(e) => {
                    eprintln!("creating {}: {e}", p.display());
                    return ExitCode::from(1);
                }
            }
        }
    }
    println!("ok");
    ExitCode::SUCCESS
}

fn usage_text() -> String {
    "inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]\n\
     \n\
     Resolves a split GGUF set, reads the `inkling2.*` shape, builds the\n\
     vocabulary from shard 0, and checks every tensor the shape requires.\n\
     Prints the totals and exits 0; a partial or malformed set exits 2.\n\
     No GPU is touched."
        .to_string()
}
