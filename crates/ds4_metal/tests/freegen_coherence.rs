//! Free-generation coherence under the app's real use case: a long, NON-repetitive
//! natural prompt → chunk-prefill (forced) → greedy-decode N tokens → print the full
//! detokenized continuation plus an ascii / unique-token metric. The chunk-flash race
//! (fixed by the raw-core half-boundary drain) manifested as ".0.0.0" garbage on long
//! free generation; this test reads the actual text so coherence is judged directly.
//!
//! Opt-in:
//!   DS4_GGUF=~/models/ds4flash-q2.gguf \
//!   DS4_PROBE_PROMPT=/path/to/essay.txt [DS4_FREEGEN_LEN=120] \
//!   cargo test --release --test freegen_coherence -- --nocapture
//! DS4_CHUNK_ATTN_ANCHOR=0 reproduces the racy baseline (expect garbage).
use ds4_engine::gguf::{GgufFile, MetaValue};
use ds4_engine::tokenizer::Vocab;
use ds4_metal::decode_runner::{DecodeRunner, DecodeSession};

fn meta_i32(g: &GgufFile, key: &str) -> Option<i32> {
    match g.get_meta(key)? {
        MetaValue::U32(v) => Some(*v as i32),
        MetaValue::I32(v) => Some(*v),
        MetaValue::U64(v) => Some(*v as i32),
        _ => None,
    }
}

fn argmax(l: &[f32]) -> i32 {
    let mut b = 0i32;
    let mut bv = f32::MIN;
    for (i, &v) in l.iter().enumerate() {
        if v > bv {
            bv = v;
            b = i as i32;
        }
    }
    b
}
fn ascii_frac(s: &str) -> f32 {
    let t = s.chars().count().max(1);
    s.chars().filter(|c| c.is_ascii()).count() as f32 / t as f32
}

#[test]
fn freegen_coherence() {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!("SKIP: DS4_GGUF unset");
        return;
    };
    let path = std::path::PathBuf::from(&p);
    if !path.is_file() {
        eprintln!("SKIP: DS4_GGUF not a file");
        return;
    }
    let ppath = std::env::var("DS4_PROBE_PROMPT").expect("set DS4_PROBE_PROMPT to a text file");
    let text = std::fs::read_to_string(&ppath).expect("read prompt");
    let n_dec: u32 = std::env::var("DS4_FREEGEN_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);
    // Force the chunk-prefill path (matches coherence_onset), so we always exercise the
    // racy core regardless of the auto-routing gate.
    if std::env::var("DS4_FREEGEN_NOFORCE").is_err() {
        std::env::set_var("DS4_CHUNK_MAX_CTX", "0");
        std::env::set_var("DS4_PREFILL_CHUNK", "8192");
    }

    let g = GgufFile::open(&path).expect("open gguf");
    let vocab = Vocab::from_gguf(&g).expect("vocab");
    let mut prompt: Vec<i32> = vocab.encode(&text).into_iter().map(|t| t as i32).collect();
    // DS4_FREEGEN_PROMPT_TOK=N: keep only the last N tokens (sweep context length).
    if let Some(n) = std::env::var("DS4_FREEGEN_PROMPT_TOK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if n < prompt.len() {
            prompt = prompt[prompt.len() - n..].to_vec();
        }
    }
    let anchor = std::env::var("DS4_CHUNK_ATTN_ANCHOR").unwrap_or_else(|_| "default".into());
    eprintln!(
        "[freegen] prompt = {} tok (raw_cap=128 → {:.1}× window), decoding {} tok, ANCHOR={anchor}",
        prompt.len(),
        prompt.len() as f32 / 128.0,
        n_dec
    );

    let eos = meta_i32(&g, "tokenizer.ggml.eos_token_id").unwrap_or(-1);
    let runner = DecodeRunner::open(&path, 128).expect("open runner");
    let mut s = DecodeSession::new(&runner);
    s.prefill(&prompt).expect("prefill");
    let mut out = Vec::with_capacity(n_dec as usize);
    let mut hit_eos = false;
    for _ in 0..n_dec {
        let t = argmax(s.logits());
        if t == eos {
            hit_eos = true;
            break;
        }
        out.push(t as u32);
        if s.step(t).is_err() {
            break;
        }
    }
    eprintln!(
        "[freegen] stopped at EOS: {hit_eos} (eos_id={eos}), generated {} tok",
        out.len()
    );
    let cont = vocab.decode(&out).unwrap_or_default();
    let uniq = out.iter().collect::<std::collections::HashSet<_>>().len();
    eprintln!(
        "[freegen] ascii_frac = {:.2}  unique_tokens = {}/{}  (garbage ≈ low ascii / low unique)",
        ascii_frac(&cont),
        uniq,
        out.len()
    );
    eprintln!("[freegen] CONTINUATION >>>\n{cont}\n<<< END");
}
