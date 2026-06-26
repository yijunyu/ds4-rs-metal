//! ds4flash REGRESSION 2 guard — end-to-end DECODE COHERENCE smoke test.
//!
//! Regression: with all kernels loading (Regression 1 fixed), ds4flash decode
//! produced GARBAGE tokens (CJK / random) instead of coherent English. Every
//! `get_function` succeeds, so it is NOT a missing kernel — it is a
//! numerically-wrong Metal kernel on the decode path (the build bakes 133
//! kernels vs a known-good older daemon's 116). A shim-presence test (see
//! `bridge_shim_presence.rs`) cannot catch this: the kernels are all THERE,
//! they just compute the wrong thing. Only running the real model and reading
//! the OUTPUT TEXT catches it.
//!
//! This is a GPU + MODEL gated gate, mirroring `scripts/ds4_lean_gate.sh`:
//! it needs Metal (Apple Silicon) and the ~86 GB q2-imatrix ds4flash gguf.
//! It is NOT a hosted-CI check — hosted runners have neither. Run it MANUALLY
//! on the Mac Studio before shipping any change to `crates/ds4_metal` /
//! `crates/ds4_engine` decode kernels.
//!
//!   Prompt : "The capital of France is the city of"
//!   Assert : greedy-argmax continuation CONTAINS "Paris"
//!            (and the decoded text is coherent ASCII, not CJK garbage).
//!
//! Run:
//!   DS4_GGUF=~/models/ds4flash-q2.gguf \
//!     cargo test -p ds4_metal --release --test ds4flash_coherence_gate -- --nocapture
//!
//! Opt-in: with DS4_GGUF unset the test SKIPS (prints a note and returns Ok),
//! so a plain `cargo test` on a dev box or CI stays green without the model.
//!
//! ⚠ NEVER kill this test mid-GPU-work (wedges the Metal GPU until reboot —
//! see CLAUDE.md). Let it finish; it decodes only ~16 tokens (~seconds warm).
#![cfg(target_os = "macos")]

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use ds4_engine::gguf::{GgufFile, MetaValue};
use ds4_engine::tokenizer::Vocab;
use ds4_metal::decode_runner::DecodeRunner;

/// Build the BPE vocab from GGUF tokenizer metadata (BOS-prefixed encode,
/// mirroring antirez's prompt encoding).
fn open_vocab(g: &GgufFile) -> Result<Vocab> {
    let str_array = |key: &str| -> Result<Vec<String>> {
        match g.get_meta(key) {
            Some(MetaValue::Array { values, .. }) => Ok(values
                .iter()
                .filter_map(|v| {
                    if let MetaValue::String(s) = v {
                        Some(s.clone())
                    } else {
                        None
                    }
                })
                .collect()),
            _ => bail!("GGUF missing string-array metadata: {key}"),
        }
    };
    let tokens = str_array("tokenizer.ggml.tokens")?;
    let merges = str_array("tokenizer.ggml.merges").unwrap_or_default();
    anyhow::ensure!(!tokens.is_empty(), "empty tokenizer.ggml.tokens");
    Ok(Vocab::new(tokens, merges))
}

fn meta_i32(g: &GgufFile, key: &str) -> Option<i32> {
    match g.get_meta(key)? {
        MetaValue::U32(v) => Some(*v as i32),
        MetaValue::I32(v) => Some(*v),
        MetaValue::U64(v) => Some(*v as i32),
        _ => None,
    }
}

/// Fraction of characters that are ASCII (letters/digits/punct/space). CJK
/// garbage decode is dominated by multi-byte non-ASCII, so this is near 1.0
/// for coherent English and low for the garbage failure mode.
fn ascii_fraction(s: &str) -> f32 {
    let total = s.chars().count();
    if total == 0 {
        return 0.0;
    }
    let ascii = s.chars().filter(|c| c.is_ascii()).count();
    ascii as f32 / total as f32
}

fn run() -> Result<()> {
    let Ok(p) = std::env::var("DS4_GGUF") else {
        eprintln!(
            "SKIP: DS4_GGUF unset — ds4flash coherence gate needs the ~86 GB \
             q2 gguf + Metal. Run: DS4_GGUF=~/models/ds4flash-q2.gguf \
             cargo test -p ds4_metal --release --test ds4flash_coherence_gate"
        );
        return Ok(());
    };
    let path = PathBuf::from(&p);
    if !path.is_file() {
        bail!("DS4_GGUF={p} is not a regular file");
    }

    // Tokenize the fixed prompt.
    let g = GgufFile::open(&path)?;
    let vocab = open_vocab(&g)?;
    let prompt_text = "The capital of France is the city of";
    let mut prompt: Vec<i32> = vocab
        .encode(prompt_text)
        .into_iter()
        .map(|t| t as i32)
        .collect();
    if let Some(bos) = meta_i32(&g, "tokenizer.ggml.bos_token_id") {
        prompt.insert(0, bos);
    }
    anyhow::ensure!(!prompt.is_empty(), "tokenizer produced no tokens");
    let eos = meta_i32(&g, "tokenizer.ggml.eos_token_id").unwrap_or(-1);
    drop(g); // release the mmap before the runner loads weights

    let n_decode: u32 = 16;
    let raw_cap = (prompt.len() as u32 + n_decode + 8).max(256);

    eprintln!(
        "ds4flash coherence gate: prompt={prompt_text:?} ({} tok), decoding {n_decode}…",
        prompt.len()
    );
    let runner = DecodeRunner::open(&path, raw_cap)
        .map_err(|e| anyhow!("DecodeRunner::open({}) failed: {e}", path.display()))?;
    let out = runner.run_argmax(&prompt, n_decode, eos)?;

    // The continuation is the tokens AFTER the prompt.
    let cont_ids: Vec<u32> = out.iter().skip(prompt.len()).map(|&t| t as u32).collect();
    let cont = vocab.decode(&cont_ids).unwrap_or_default();
    eprintln!("continuation: {cont:?}");

    // Assertion 1 (strong): the model knows the capital of France.
    let says_paris = cont.to_lowercase().contains("paris");
    // Assertion 2 (weak, catches CJK garbage even if Paris drifts):
    // coherent English output is essentially all ASCII.
    let frac = ascii_fraction(&cont);

    if !says_paris {
        // Not fatal on its own (sampling/quant can drift the exact word), but
        // combined with low ASCII fraction it is the garbage-decode regression.
        eprintln!("WARN: continuation does not contain \"Paris\" (ascii_frac={frac:.2})");
    }
    anyhow::ensure!(
        frac >= 0.90,
        "REGRESSION 2: ds4flash decode is GARBAGE — only {frac:.2} of the \
         continuation is ASCII (CJK/random-token failure mode). Output: {cont:?}"
    );
    anyhow::ensure!(
        says_paris,
        "REGRESSION 2: ds4flash decode is coherent ASCII but does NOT name \
         Paris — likely a decode-path kernel numerically wrong. Output: {cont:?}"
    );

    eprintln!("✅ ds4flash coherence gate PASSED — continuation names Paris, coherent ASCII.");
    Ok(())
}

#[test]
fn ds4flash_decodes_coherent_paris() {
    run().expect("ds4flash coherence gate");
}
