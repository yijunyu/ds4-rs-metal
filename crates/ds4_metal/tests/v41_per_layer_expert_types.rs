//! The per-layer expert types, read from the real shard set.
//!
//! This closes the chain the kernel work needs: file → `expert_types` →
//! `MoeExpertQuant` → kernel name and row stride. The other half is pinned by
//! `v41_moe_quant_table` (every combination names a kernel the emitted library
//! actually defines) and by `v41_moe_id_sources_agree` (the resolved kernels
//! produce the reference's bytes).
//!
//! What this one asserts is that the mix is **real and non-uniform**. Nothing in
//! the GGUF metadata announces it; Unsloth's dynamic recipe is visible only in
//! the per-tensor types, which is exactly why a model-wide choice is wrong and
//! why reading beats assuming.
use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::MoeExpertQuant;
use ds4_metal::v41_gpu::V41Source;
use std::path::PathBuf;

fn shard_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

#[test]
fn ud_iq1_s_holds_three_distinct_expert_recipes_across_its_forty_layers() {
    let dir = shard_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no UD-IQ1_S shard set at {}", dir.display());
        return;
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);

    let mut seen: Vec<(GgmlType, GgmlType)> = Vec::new();
    let mut per_layer = Vec::new();
    for layer in 0..40 {
        let (gate, up, down) = src
            .expert_types(layer)
            .unwrap_or_else(|e| panic!("layer {layer} expert types: {e}"));
        assert_eq!(gate, up, "layer {layer} has gate {gate:?} but up {up:?}");
        let quant = MoeExpertQuant { gate_up: gate, down };
        // Every layer the file holds must resolve to a kernel that exists, or
        // the model loads and bails mid-decode.
        quant
            .pair_kernel(5120)
            .unwrap_or_else(|e| panic!("layer {layer}: {e}"));
        quant
            .sum6_kernel(2304)
            .unwrap_or_else(|e| panic!("layer {layer}: {e}"));
        if !seen.contains(&(gate, down)) {
            seen.push((gate, down));
        }
        per_layer.push((gate, down));
    }

    // The three recipes, and the layers they fall on. Measured from the tensor
    // table, so this is a record of the file rather than a guess about it.
    let want = |g: GgmlType, d: GgmlType| -> Vec<usize> {
        per_layer.iter().enumerate().filter(|(_, p)| **p == (g, d)).map(|(i, _)| i).collect()
    };
    let all_iq1 = want(GgmlType::IQ1_S, GgmlType::IQ1_S);
    let mixed = want(GgmlType::IQ1_S, GgmlType::IQ2_XXS);
    let all_iq2 = want(GgmlType::IQ2_XXS, GgmlType::IQ2_XXS);
    eprintln!("IQ1_S/IQ1_S   layers {all_iq1:?}");
    eprintln!("IQ1_S/IQ2_XXS layers {mixed:?}");
    eprintln!("IQ2_XXS/IQ2_XXS layers {all_iq2:?}");

    assert_eq!(all_iq1, (0..20).collect::<Vec<_>>());
    assert_eq!(mixed, vec![20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 35, 36, 37, 38]);
    assert_eq!(all_iq2, vec![30, 31, 32, 33, 34, 39]);
    assert_eq!(all_iq1.len() + mixed.len() + all_iq2.len(), 40);

    // The claim that makes per-layer selection necessary rather than tidy: the
    // mixed recipe exists, so no single (gate_up, down) pair covers the model.
    assert!(
        !mixed.is_empty(),
        "no layer mixes IQ1_S gate/up with an IQ2_XXS down, so a model-wide choice \
         would have been enough and this machinery is unjustified"
    );
    assert_eq!(seen.len(), 3, "expected three distinct recipes, found {}: {seen:?}", seen.len());
}
