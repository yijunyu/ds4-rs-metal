//! Can `v41_step::decode_step` read this export's weights at all?
//!
//! The walk reads thirty-four tensors a layer and the old one hardcoded each
//! one's type, so a new export was a `panic!` per tensor until someone found it.
//! This asks the question once, of the whole file, and without a hand-written
//! list of names to drift from: every matvec-shaped tensor's type must be one
//! `plain_kind` accepts.
//!
//! "Matvec-shaped" is derived rather than listed — two or more dimensions, and
//! not one of the three things the walk does NOT read through a plain matvec:
//! the routed experts (their own paired and summed kernels), the engram table
//! (a row codec), and the router (asserted F32 at its own call site).
#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_step::plain_kind;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Tensors the walk reads by some route other than a plain matvec.
fn read_another_way(name: &str) -> bool {
    name.contains("_exps.weight")            // paired / summed expert kernels
        || name.contains("per_layer_token_embd") // the engram row codec
        || name.contains("engram_embd")          // ditto, per-layer spelling
        || name.contains("ffn_gate_inp")         // asserted F32 at its call site
        || name == "token_embd.weight" // its own row decode, F16 or Q6_K
}

fn check(label: &str, tensors: Vec<(String, GgmlType, usize)>) {
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut refused: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for (name, ttype, ndims) in tensors {
        if ndims < 2 || read_another_way(&name) {
            continue;
        }
        checked += 1;
        *by_type.entry(format!("{ttype:?}")).or_default() += 1;
        if let Err(e) = plain_kind(ttype) {
            refused.push(format!("{name} ({ttype:?}): {e}"));
        }
    }
    eprintln!("{label}: {checked} matvec-shaped tensors, by type:");
    for (t, n) in &by_type {
        eprintln!("    {t:9} {n:5}");
    }
    assert!(checked > 100, "{label}: only {checked} tensors examined, which cannot be the model");
    assert!(
        refused.is_empty(),
        "{label}: {} tensors hold a type no plain matvec reads:\n  {}",
        refused.len(),
        refused.iter().take(8).cloned().collect::<Vec<_>>().join("\n  ")
    );
}

#[test]
fn the_walk_can_read_every_matvec_weight_in_ud_iq1_s() {
    let home = std::env::var("HOME").unwrap_or_default();
    let dir = std::env::var("DS4_V41_IQ1S_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S")));
    if !dir.is_dir() {
        eprintln!("SKIP: no shard set at {}", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let tensors: Vec<(String, GgmlType, usize)> = g
        .names_containing("")
        .into_iter()
        .map(|n| {
            let h = g.handle(&n).expect("a listed name has a handle");
            (n, h.ttype, h.dims.len())
        })
        .collect();
    check("UD-IQ1_S", tensors);
}

#[test]
fn the_walk_can_read_every_matvec_weight_in_the_q2_export() {
    let path = std::env::var("DS4_V41_GGUF").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(
            "/Volumes/Data/deepseek-v41-1017-experiment/\
             DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf",
        )
    });
    if !path.is_file() {
        eprintln!("SKIP: no single-file export at {}", path.display());
        return;
    }
    let g = GgufFile::open(&path).expect("open");
    let tensors: Vec<(String, GgmlType, usize)> =
        g.tensors.iter().map(|t| (t.name.clone(), t.ttype, t.dims.len())).collect();
    check("Q2-imatrix", tensors);
}

/// Anti-vacuity: `plain_kind` must still refuse something, or the two tests
/// above only mean every branch returns Ok.
#[test]
fn a_type_with_no_plain_matvec_is_refused() {
    for ty in [GgmlType::IQ1_S, GgmlType::IQ2_XXS, GgmlType::Q2_K, GgmlType::IQ4_NL] {
        let e = plain_kind(ty).expect_err("{ty:?} should have no plain matvec");
        assert!(
            format!("{e}").contains("no plain matvec"),
            "unexpected refusal for {ty:?}: {e}"
        );
    }
    // And the ones the walk needs are accepted, so the refusals above are not
    // passing because everything fails.
    for ty in [
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::Q8_0,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::BF16,
    ] {
        plain_kind(ty).unwrap_or_else(|e| panic!("{ty:?} should be readable: {e}"));
    }
}
