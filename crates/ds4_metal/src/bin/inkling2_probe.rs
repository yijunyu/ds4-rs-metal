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
    eprintln!("usage: inkling2_probe <model-dir | shard.gguf> [--expect-bytes N]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut path: Option<PathBuf> = None;
    let mut expect_bytes: Option<u64> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--expect-bytes" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(n) => expect_bytes = Some(n),
                None => {
                    eprintln!("--expect-bytes needs a byte count");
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
