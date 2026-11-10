//! The two V4.1-1017 exports describe one model in two metadata vocabularies,
//! and `V41Shape::from_gguf` has to read both.
//!
//! Found while staging the decode KPI: the local `IQ2_XXS-Q2_K-imatrix` export
//! uses the flat HuggingFace spellings (`num_hidden_layers`,
//! `n_routed_experts`, `num_experts_per_tok`, `hidden_size`, `vocab_size`),
//! while Unsloth's `UD-IQ1_S` shard set uses llama.cpp's canonical ones
//! (`block_count`, `expert_count`, `expert_used_count`, `embedding_length`) and
//! **has no `vocab_size` at all**. `from_gguf` already listed alternates for
//! four of the five fields it reads; `n_vocab` was the one that did not, so the
//! entire shape read failed on a single absent key.
//!
//! This gate drives the real files rather than a fixture, because the defect was
//! a disagreement BETWEEN two real exports — a fixture would have been written
//! from whichever vocabulary the author had in mind, which is how the gap got
//! here in the first place.
use ds4_engine::gguf::{self, GgufFile};
use ds4_metal::v41_gpu::V41Shape;
use std::path::{Path, PathBuf};

/// The token vocabulary both exports agree on, by two different routes.
const N_VOCAB: u32 = 129_280;
/// The engram hash space. NOT the vocabulary, and 123x larger.
const ENGRAM_HASH_SPACE: u32 = 16_000_000;

fn local_export() -> PathBuf {
    std::env::var("DS4_V41_LOCAL_GGUF").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(
            "/Volumes/Data/deepseek-v41-1017-experiment/\
             DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf",
        )
    })
}

fn unsloth_config_shard() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_SHARD1").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!(
            "{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S/\
             DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"
        ))
    })
}

fn shape_of(p: &Path) -> Option<(V41Shape, GgufFile)> {
    if !p.exists() {
        eprintln!("   SKIPPED, not on this host: {}", p.display());
        return None;
    }
    let g = GgufFile::open(p).unwrap_or_else(|e| panic!("opening {}: {e:#}", p.display()));
    let s = V41Shape::from_gguf(&g)
        .unwrap_or_else(|e| panic!("reading the shape from {}: {e:#}", p.display()));
    Some((s, g))
}

#[test]
fn both_metadata_vocabularies_read_as_the_same_v41_shape() {
    let mut checked = 0;
    for (label, path) in [
        ("local flat-spelling export", local_export()),
        ("Unsloth UD-IQ1_S config shard", unsloth_config_shard()),
    ] {
        println!("== {label}");
        let Some((s, g)) = shape_of(&path) else { continue };
        checked += 1;
        // Prove the fallback is LOAD-BEARING rather than decoration: say, per
        // file, whether the direct key is even there. On the Unsloth export it
        // is absent, so without the token-table fallback this read fails
        // outright -- which is the defect this gate exists for.
        let direct = gguf::meta_u32(&g, &["deepseek41.vocab_size"]);
        println!("   deepseek41.vocab_size present: {direct:?}");
        if path == unsloth_config_shard() {
            assert!(
                direct.is_none(),
                "the Unsloth export grew a deepseek41.vocab_size key; this gate's                  premise changed and the fallback is no longer exercised by it"
            );
        }
        s.check().unwrap_or_else(|e| panic!("{label} is not V4.1-shaped: {e:#}"));
        assert_eq!(s.n_vocab, N_VOCAB, "{label}: wrong vocab size");
        println!(
            "   n_layer {} d_embd {} n_vocab {} n_expert {} used {}",
            s.n_layer, s.d_embd, s.n_vocab, s.n_expert, s.n_expert_used
        );
    }
    assert!(
        checked > 0,
        "neither export is on this host, so this gate proved nothing. Set \
         DS4_V41_LOCAL_GGUF or DS4_V41_IQ1S_SHARD1."
    );
    println!("{checked} of 2 exports present and V4.1-shaped");
}

/// The near-miss that must never be taken as the vocabulary.
///
/// `deepseek41.engram.vocab_size` sits one dotted segment away from the key the
/// shape wants and is 16,000,000 against a real vocab of 129,280. A fallback
/// that reached for it would size the output head 123x too large, and the
/// failure would appear as an allocation error or a garbage argmax, nowhere
/// near the line that chose it.
#[test]
fn the_engram_hash_space_is_not_the_vocabulary() {
    let p = unsloth_config_shard();
    if !p.exists() {
        eprintln!("SKIPPED, not on this host: {}", p.display());
        return;
    }
    let g = GgufFile::open(&p).expect("open the config shard");
    let engram = gguf::meta_u32(&g, &["deepseek41.engram.vocab_size"])
        .expect("the Unsloth export carries deepseek41.engram.vocab_size");
    assert_eq!(engram, ENGRAM_HASH_SPACE, "the engram hash space moved");
    assert_ne!(
        engram, N_VOCAB,
        "if these ever coincide this gate stops being able to catch the confusion"
    );
    let s = V41Shape::from_gguf(&g).expect("shape");
    assert_eq!(
        s.n_vocab, N_VOCAB,
        "the shape took the engram hash space as the vocabulary"
    );
    println!(
        "engram hash space {engram} is {}x the vocabulary {N_VOCAB}, and the shape took the latter",
        engram / N_VOCAB
    );
}
