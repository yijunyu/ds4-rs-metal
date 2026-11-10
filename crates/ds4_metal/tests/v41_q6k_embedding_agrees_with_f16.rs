//! The Q6_K embedding row, against the same model's F16 one.
//!
//! V4.1-1017 exists as two quantisations of the same weights: the IQ2_XXS/Q2_K
//! imatrix export keeps `token_embd` at **F16**, and Unsloth's UD-IQ1_S
//! quantises it to **Q6_K**. So the F16 row is an oracle for the Q6_K one that
//! owes nothing to our decode — the two files were produced independently from
//! the same source weights.
//!
//! This is the check the embedding path needed. `embed_token_hc_from` was
//! F16-only and bailed on anything else, which is why UD-IQ1_S could not reach
//! the first layer; teaching it Q6_K without an oracle would have been widening
//! a type list, which is the failure mode `gguf.rs` warns about.
#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgufFile;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_gpu::{self, V41Shape, V41Source};
use std::path::PathBuf;

fn iq1s_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

fn q2_path() -> PathBuf {
    std::env::var("DS4_V41_GGUF").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(
            "/Volumes/Data/deepseek-v41-1017-experiment/\
             DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf",
        )
    })
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

#[test]
fn the_q6_k_embedding_rows_agree_with_the_f16_export() {
    let (dir, q2) = (iq1s_dir(), q2_path());
    if !dir.is_dir() {
        eprintln!("SKIP: no UD-IQ1_S shard set at {}", dir.display());
        return;
    }
    if !q2.is_file() {
        eprintln!("SKIP: no F16-embedding export at {}", q2.display());
        return;
    }

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let sharded = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let iq1s = V41Source::Sharded(&sharded);
    let shape_a = V41Shape::from_gguf(sharded.meta_gguf()).expect("shape");

    let g = GgufFile::open(&q2).expect("open the Q2 export");
    let src = ds4_engine::layer_view::MmapSource::open(&q2).expect("mmap");
    let f16_src = V41Source::Single { g: &g, bytes: src.as_slice() };
    let shape_b = V41Shape::from_gguf(&g).expect("shape");

    assert_eq!(shape_a.d_embd, shape_b.d_embd, "the two exports disagree on d_embd");
    assert_eq!(shape_a.n_vocab, shape_b.n_vocab, "the two exports disagree on the vocabulary");
    assert_eq!(
        iq1s.span("token_embd.weight").unwrap().ttype,
        ds4_engine::gguf::GgmlType::Q6_K,
        "this test is pointless unless UD-IQ1_S really holds a Q6_K table"
    );
    assert_eq!(
        f16_src.span("token_embd.weight").unwrap().ttype,
        ds4_engine::gguf::GgmlType::F16,
        "the oracle export is not F16"
    );

    // Spread across the table rather than clustered: a stride bug shows up far
    // from token 0, not near it.
    const TOKENS: &[u32] = &[0, 1, 2, 17, 1000, 32_000, 64_000, 100_000, 129_279];
    let d = shape_a.d_embd as usize;
    let mut worst = 1.0f64;
    let mut rows = Vec::new();
    for &t in TOKENS {
        let a = v41_gpu::embed_token_hc_from(&iq1s, t, &shape_a).expect("Q6_K row");
        let b = v41_gpu::embed_token_hc_from(&f16_src, t, &shape_b).expect("F16 row");
        assert_eq!(a.len(), b.len(), "token {t}: the two rows are different widths");
        assert_eq!(a.len(), d * shape_a.n_hc as usize, "token {t}: not n_hc copies of d");
        let c = cosine(&a[..d], &b[..d]);
        eprintln!("token {t:6}  cosine {c:+.6}");
        assert!(c > 0.999, "token {t}: Q6_K and F16 rows agree only to {c:+.6}");
        worst = worst.min(c);
        rows.push(a[..d].to_vec());
    }
    eprintln!("worst cosine over {} tokens: {worst:+.6}", TOKENS.len());

    // The control that makes the above mean something: a MISMATCHED pair must
    // NOT agree. Without it, a reader returning the same row for every token
    // would pass every assertion so far.
    let other = v41_gpu::embed_token_hc_from(&f16_src, TOKENS[4], &shape_b).expect("F16 row");
    let mismatched = cosine(&rows[0], &other[..d]);
    eprintln!("control: token {} vs token {} is {mismatched:+.6}", TOKENS[0], TOKENS[4]);
    assert!(
        mismatched.abs() < 0.5,
        "two different tokens' rows agree to {mismatched:+.6}, so the reader is not \
         addressing by token"
    );

    // And the HC replication is real rather than zero padding.
    let first = v41_gpu::embed_token_hc_from(&iq1s, 17, &shape_a).expect("Q6_K row");
    for lane in 1..shape_a.n_hc as usize {
        assert_eq!(
            &first[..d],
            &first[lane * d..(lane + 1) * d],
            "HC lane {lane} is not a copy of the embedding row"
        );
    }
}
