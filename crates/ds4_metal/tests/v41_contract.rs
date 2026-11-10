//! The V4.1 shape and weight contract, read from the real file.
//!
//! Needs the 341 GB Q2 model; set DS4_V41_GGUF. Skipped without it, and says so
//! rather than passing quietly.

#![cfg(target_os = "macos")]

use ds4_metal::v41_gpu::{self, V41Shape, V41Weights, EXPECTED};

fn gguf() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF").ok().map(std::path::PathBuf::from).or_else(|| {
        let d = std::path::PathBuf::from("/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf");
        d.is_file().then_some(d)
    })?;
    p.is_file().then_some(p)
}

/// The layer predicates are the thing V4's shape gets wrong, so they are checked
/// against the reference's own functions without needing the file.
#[test]
fn layer_predicates_match_the_reference() {
    // ds4_layer_compress_ratio, V4.1 variant: `il < 2 ? 0 : il < 20 ? 2 : 1`.
    assert_eq!(v41_gpu::compress_ratio(0), 0);
    assert_eq!(v41_gpu::compress_ratio(1), 0);
    assert_eq!(v41_gpu::compress_ratio(2), 2);
    assert_eq!(v41_gpu::compress_ratio(19), 2);
    assert_eq!(v41_gpu::compress_ratio(20), 1);
    assert_eq!(v41_gpu::compress_ratio(39), 1);
    // A ratio of 1 is NOT "uncompressed": V4's `> 1` predicate would read every
    // layer from 20 on as uncompressed and never fire the indexer there.
    assert!(v41_gpu::is_index_source(20) && v41_gpu::compress_ratio(20) == 1);

    let kv: Vec<usize> = (0..40).filter(|l| v41_gpu::is_kv_source(*l)).collect();
    assert_eq!(kv, vec![2, 8, 14, 20], "ds41_kv_source");
    let idx: Vec<usize> = (0..40).filter(|l| v41_gpu::is_index_source(*l)).collect();
    assert_eq!(idx, vec![2, 8, 14, 20, 24, 28, 32, 36], "ds41_index_source");
    let eng: Vec<usize> = (0..40).filter(|l| v41_gpu::is_engram_layer(*l)).collect();
    assert_eq!(eng, vec![1, 14], "ds41_engram_layer");

    // Four caches, each written by exactly one source layer and read by a span.
    for (layer, owner) in [(0, 0), (7, 0), (8, 1), (13, 1), (14, 2), (19, 2), (20, 3), (39, 3)] {
        assert_eq!(v41_gpu::cache_owner(layer), owner, "owner of layer {layer}");
    }
    for owner in 0..4 {
        let writers: Vec<usize> = (0..40)
            .filter(|l| v41_gpu::is_kv_source(*l) && v41_gpu::cache_owner(*l) == owner)
            .collect();
        assert_eq!(writers.len(), 1, "cache {owner} must have exactly one writer, got {writers:?}");
    }
}

/// The epsilon is the one number a tolerance would hide.
#[test]
fn rms_epsilon_is_the_v41_one_not_v4s() {
    assert_eq!(EXPECTED.rms_eps, 1e-20, "V4.1 uses 1e-20; V4's 1e-6 is 14 orders out");
    assert_eq!(EXPECTED.n_lora_q, 1280, "V4.1 q_lora is 1280, V4's is 1024");
}

#[test]
fn real_file_supplies_the_whole_contract() {
    let Some(path) = gguf() else {
        eprintln!(
            "SKIP real_file_supplies_the_whole_contract: no V4.1 GGUF \
             (set DS4_V41_GGUF). The contract was NOT checked against a file."
        );
        return;
    };
    let (g, shape) = V41Weights::open(&path).expect("open and read the shape");
    assert_eq!(shape, EXPECTED, "the file's shape differs from V4.1's");

    let w = V41Weights::resolve(&g, shape.clone()).expect("resolve every tensor");
    assert_eq!(w.layers.len(), 40);
    assert_eq!(w.global.len(), v41_gpu::GLOBAL.len());

    // Anti-vacuity: the per-layer counts must DIFFER by layer, or the resolver is
    // asking for the same set everywhere and the predicates are doing nothing.
    let plain = v41_gpu::PER_LAYER.len();
    let kv = v41_gpu::KV_SOURCE_ONLY.len();
    let gate = v41_gpu::RATIO2_ONLY.len();
    let ikey = v41_gpu::INDEXER_KEY_ONLY.len();
    let iq = v41_gpu::INDEXER_QUERY_ONLY.len();
    let eng = v41_gpu::ENGRAM_ONLY.len();
    assert_eq!(w.layers[0].len(), plain, "layer 0 is plain");
    assert_eq!(w.layers[1].len(), plain + eng, "layer 1 carries an engram");
    assert_eq!(w.layers[2].len(), plain + kv + gate + ikey + iq, "layer 2 publishes at ratio 2 and indexes");
    assert_eq!(w.layers[14].len(), plain + kv + gate + ikey + iq + eng, "layer 14 is all of it");
    // Layer 20 publishes at ratio 1, so it has NO compressor gate: ratio 2 pools
    // pairs and needs the gate's scores, ratio 1 copies. A resolver that asked
    // every KV source for the gate would refuse this model.
    assert_eq!(w.layers[20].len(), plain + kv + ikey + iq, "layer 20 publishes at ratio 1, no gate");
    // Layer 24 forms indexer QUERIES but publishes no keys: the keys it scores
    // against were written into its cache by layer 20.
    assert_eq!(w.layers[24].len(), plain + iq, "layer 24 queries the indexer but publishes nothing");
    assert_eq!(w.layers[39].len(), plain, "layer 39 is plain");
    assert!(
        w.layers[2].len() != w.layers[20].len() && w.layers[20].len() != w.layers[24].len(),
        "the four layer classes must differ in size, or the predicates do nothing"
    );

    // The engram table is most of the file and is never resident: ~101 GiB a
    // layer, read 24 rows at a time by hash. Assert the shape rather than trust it.
    let engram = g
        .tensors
        .iter()
        .find(|t| t.name == "blk.1.engram_embd.weight")
        .expect("engram table");
    assert_eq!(engram.dims[0], 264, "an engram row is 264 bytes: 256 E4M3 + 8 E8M0");
    assert!(engram.dims[1] > 300_000_000, "engram rows: {}", engram.dims[1]);

    eprintln!(
        "V4.1 contract OK: 40 layers, {} global tensors, engram {} x {} rows",
        w.global.len(),
        engram.dims[0],
        engram.dims[1]
    );
}
