//! V4.1's compressed-KV publish and its indexer, on the reference's kernels.
//!
//! This is the path layers 0 and 1 do not have. `ds4_layer_compress_ratio` is 0
//! for them, 2 for layers 2-19 and 1 for 20+, so the compressor, the pooling,
//! the FP4 key cache and the indexer scoring all first exist at **layer 2** —
//! and at ratio 2 the publish only completes on odd positions, because
//! `(pos + 1) % ratio == 0` gates it. So every row here is layer 2, and the
//! full publish is at **position 1**, not 0.
//!
//! Position 1 also makes two things testable that layer 0 cannot:
//! - the rope's base-160000 table with its YaRN ramp, which `ds4_layer_compress_ratio(il) != 0`
//!   selects and which `v41_rope_and_quant` gates as a pure function;
//! - a position where the rope is not the identity.
//!
//! The inputs are `index/*.f32`, `DS4_V41_TAP_FULL` dumps of the tap's own
//! `attn_norm`, `attn_qr`, `pool_kv` and `pool_score`. Each is checked against
//! its own fixture row first, so a mismatch downstream cannot be the input.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::V41Bridge;
use ds4_metal::v41_gpu::{self, V41Shape};

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");

/// The layer every row in this file is about.
const L: u32 = 2;

fn stage_row(pos: u32, layer: u32, stage: &str) -> Option<(u32, u64)> {
    STAGES.lines().find_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || f[2] != stage {
            return None;
        }
        if f[0].parse::<u32>().ok()? != pos || f[1].parse::<u32>().ok()? != layer {
            return None;
        }
        Some((f[3].parse().ok()?, u64::from_str_radix(f[4], 16).ok()?))
    })
}

fn want(pos: u32, stage: &str) -> (u32, u64) {
    stage_row(pos, L, stage)
        .unwrap_or_else(|| panic!("no {stage} row at layer {L} position {pos}"))
}

fn hash(v: &[f32]) -> u64 {
    v41_gpu::fnv1a64(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

macro_rules! fixture {
    ($name:literal) => {
        floats(include_bytes!(concat!("v41_ref/index/", $name, ".f32")))
    };
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// Every checked-in input must be the fixture row it claims to be.
#[test]
fn the_checked_in_index_inputs_are_the_fixture_rows() {
    for (pos, stage, v) in [
        (0u32, "attn_norm", fixture!("pos0_layer2_attn_norm")),
        (1, "attn_norm", fixture!("pos1_layer2_attn_norm")),
        (1, "attn_qr", fixture!("pos1_layer2_attn_qr")),
        (0, "pool_kv", fixture!("pos0_layer2_pool_kv")),
        (0, "pool_score", fixture!("pos0_layer2_pool_score")),
    ] {
        let (n, h) = want(pos, stage);
        assert_eq!(
            v.len() as u32,
            n,
            "position {pos} {stage}: {} floats for a {n}-wide row",
            v.len()
        );
        assert_eq!(
            hash(&v),
            h,
            "position {pos} {stage}: the checked-in dump is not the fixture's row"
        );
    }
    // The two positions' norms must differ, or running both proves nothing.
    assert_ne!(
        hash(&fixture!("pos0_layer2_attn_norm")),
        hash(&fixture!("pos1_layer2_attn_norm")),
        "the two positions' attention norms are identical"
    );
    // pool_score is 512 wide, not 1. `attn_compressor_gate` is [5120, 512] and
    // `ds4_gpu_dsv41_pool2` validates `width * rows` floats in it; the tap
    // recorded one float at first and called it the stage.
    assert_eq!(want(0, "pool_score").0, 512, "pool_score is not 512 wide");
}

/// The structural facts this file rests on, taken from the fixture rather than
/// assumed: layers 0 and 1 have none of this, layer 2 publishes, and at ratio 2
/// the publish completes only on odd positions.
#[test]
fn the_compressed_path_exists_at_layer_2_and_only_on_odd_positions() {
    for stage in ["pool_kv", "pool_score", "pool_latent"] {
        for layer in [0u32, 1] {
            assert!(
                stage_row(0, layer, stage).is_none() && stage_row(1, layer, stage).is_none(),
                "layer {layer} has a {stage} row, but its compress ratio is 0"
            );
        }
        assert!(stage_row(1, L, stage).is_some(), "layer {L} has no {stage} row at position 1");
    }
    // The publish's own stages exist at position 1 and NOT at position 0.
    for stage in ["pool_latent_normed", "index_k", "pool_published", "index_q", "index_scores"] {
        assert!(
            stage_row(0, L, stage).is_none(),
            "{stage} appears at position 0, but (0 + 1) % 2 != 0 so the publish cannot complete \
             there"
        );
        assert!(stage_row(1, L, stage).is_some(), "{stage} is missing at position 1");
    }
    // One compressed row exists at position 1: n_comp = (1 + 1) / 2.
    assert_eq!(want(1, "index_scores").0, 1, "there is not exactly one compressed row scored");
    assert_eq!(want(1, "index_q").0, 32 * 128, "index_q is not n_indexer_head x 128");
    assert_eq!(want(1, "index_weights").0, 32, "index_weights is not one per indexer head");
}

/// `ds41_attention_publish` at layer 2: the compressor matvecs at both
/// positions, the pooling at position 1, then the compressor norm, the indexer
/// key, its rope and its FP4 quantization.
#[test]
fn the_compressed_kv_publish_matches_the_reference() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_compressed_kv_publish_matches_the_reference: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_compressed_kv_publish_matches_the_reference: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let eps = v41_gpu::EXPECTED.rms_eps;
    let kv_lora = shape.head_dim; // 512, the compressed latent width
    let f16 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{L}.{name}"), GgmlType::F16)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .0
    };
    let f32t = |name: &str| {
        v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{L}.{name}")).expect("f32 tensor")
    };

    // The two compressor matvecs, at both positions. `ds41_matmul(..., ratio == 1)`
    // means NO BF16 round at ratio 2, and the gate below is what catches an
    // added one; the gate projection never rounds either.
    for (pos, norm) in [
        (0u32, fixture!("pos0_layer2_attn_norm")),
        (1, fixture!("pos1_layer2_attn_norm")),
    ] {
        let kv = bridge
            .matmul_f16(f16("attn_compressor_kv.weight"), d, kv_lora, &norm)
            .expect("compressor kv");
        let (n, h) = want(pos, "pool_kv");
        assert_eq!(kv.len() as u32, n);
        assert_eq!(
            hash(&kv),
            h,
            "position {pos} pool_kv differs: ours {:016x}, his {h:016x}. At compress ratio 2 \
             `ds41_matmul` is called with round = `ratio == 1`, i.e. FALSE, so a BF16 round \
             here is the first suspect.",
            hash(&kv)
        );
        let score = bridge
            .matmul_f16(f16("attn_compressor_gate.weight"), d, kv_lora, &norm)
            .expect("compressor gate");
        let (n, h) = want(pos, "pool_score");
        assert_eq!(score.len() as u32, n);
        assert_eq!(
            hash(&score),
            h,
            "position {pos} pool_score differs: ours {:016x}, his {h:016x}",
            hash(&score)
        );
    }

    // `ds4_gpu_dsv41_pool2` at position 1, with position 0's row as the
    // `previous` pair. At position 0 it writes NOTHING: pairs is
    // (rows + (start & 1)) / 2 = 0, so the kernel is not dispatched and the
    // call only stores this row for the next position.
    let prev_kv = fixture!("pos0_layer2_pool_kv");
    let prev_score = fixture!("pos0_layer2_pool_score");
    assert!(
        bridge
            .pool2(&prev_kv, &prev_score, &prev_kv, &prev_score, kv_lora, 0)
            .expect("pool2 at an even position")
            .is_none(),
        "pool2 produced a row at position 0, where `pairs` is zero"
    );
    let norm1 = fixture!("pos1_layer2_attn_norm");
    let kv1 =
        bridge.matmul_f16(f16("attn_compressor_kv.weight"), d, kv_lora, &norm1).expect("kv");
    let score1 = bridge
        .matmul_f16(f16("attn_compressor_gate.weight"), d, kv_lora, &norm1)
        .expect("score");
    let latent = bridge
        .pool2(&kv1, &score1, &prev_kv, &prev_score, kv_lora, 1)
        .expect("his pool2")
        .expect("position 1 pools a pair");
    let (n, h) = want(1, "pool_latent");
    assert_eq!(latent.len() as u32, n);
    assert_eq!(
        hash(&latent),
        h,
        "pool_latent differs: ours {:016x}, his {h:016x}. The operands are THIS position's kv \
         and score with the PREVIOUS position's as the second half of the pair.",
        hash(&latent)
    );

    // The compressor norm, then the indexer key: matvec, its own norm, the
    // rope at `pos + 1 - ratio` (= 0 here, NOT the position), and FP4 E8M0.
    let normed = bridge
        .rms_norm_weight_bf16(&latent, &f32t("attn_compressor_norm.weight"), eps)
        .expect("compressor norm");
    let (n, h) = want(1, "pool_latent_normed");
    assert_eq!(normed.len() as u32, n);
    assert_eq!(
        hash(&normed),
        h,
        "pool_latent_normed differs: ours {:016x}, his {h:016x}",
        hash(&normed)
    );

    let mut index_k = bridge
        .matmul_f16(f16("indexer.attn_k.weight"), kv_lora, 128, &normed)
        .expect("indexer k");
    bridge.bf16_round(&mut index_k).expect("bf16");
    index_k = bridge
        .rms_norm_weight_bf16(&index_k, &f32t("indexer.k_norm.weight"), eps)
        .expect("k norm");
    // ROPE POSITION: `rope_pos = pos + 1 - ratio` = 0, not 1. The compressed
    // row stands for the PAIR, so it carries the pair's first position. A port
    // that used `pos` here would rotate by one place too many.
    bridge.rope(&mut index_k, 128, 1, 0, true, false).expect("indexer k rope");
    bridge.quantize(&mut index_k, 128, 1, 2).expect("fp4 e8m0");
    let (n, h) = want(1, "index_k");
    assert_eq!(index_k.len() as u32, n);
    assert_eq!(
        hash(&index_k),
        h,
        "index_k differs: ours {:016x}, his {h:016x}. Suspects: the rope position (pos + 1 - \
         ratio = 0, not {}), the compressed frequency table, and the FP4 format (E8M0 here, \
         E4M3 for the latent).",
        hash(&index_k),
        1
    );

    // The published compressed row: the same rope on the 512-wide latent, then
    // FP4 E4M3 — a DIFFERENT format from the key's E8M0.
    let mut published = normed.clone();
    bridge.rope(&mut published, 512, 1, 0, true, false).expect("latent rope");
    bridge.quantize(&mut published, 512, 1, 3).expect("fp4 e4m3");
    let (n, h) = want(1, "pool_published");
    assert_eq!(published.len() as u32, n);
    assert_eq!(
        hash(&published),
        h,
        "pool_published differs: ours {:016x}, his {h:016x}",
        hash(&published)
    );
    // The two formats must not agree, or naming either one would do.
    let other = {
        let mut v = normed.clone();
        bridge.rope(&mut v, 512, 1, 0, true, false).expect("rope");
        bridge.quantize(&mut v, 512, 1, 2).expect("fp4 e8m0");
        v
    };
    assert_ne!(
        hash(&other),
        hash(&published),
        "FP4 E8M0 and E4M3 give the same bits on this row, so the format argument is untested"
    );
    // And the rope position must matter: position 1 must differ from 0.
    let at_one = {
        let mut v = normed.clone();
        bridge.rope(&mut v, 512, 1, 1, true, false).expect("rope");
        bridge.quantize(&mut v, 512, 1, 3).expect("fp4");
        v
    };
    assert_ne!(
        hash(&at_one),
        hash(&published),
        "roping at position 1 instead of `pos + 1 - ratio` = 0 gives the same bits, so this \
         gate does not pin the pair's position"
    );
    eprintln!(
        "layer {L} publish at position 1: pool_latent {:016x}, normed {:016x}, index_k \
         {:016x}, published {:016x}",
        hash(&latent),
        hash(&normed),
        hash(&index_k),
        hash(&published)
    );
}

/// `ds41_attention_select_published` at layer 2 position 1: the indexer query,
/// its per-head weights, and the score against the one published key.
#[test]
fn the_indexer_scoring_matches_the_reference() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_indexer_scoring_matches_the_reference: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_indexer_scoring_matches_the_reference: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let heads = shape.n_indexer_head;
    let head_dim = shape.n_indexer_head_dim;
    let f16 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{L}.{name}"), GgmlType::F16)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .0
    };

    // index_q = matvec(indexer.attn_q_b, attn_qr) with a BF16 round, the rope
    // at THIS position (not the pair's), then FP4 E8M0 over 32 rows of 128.
    let qr = fixture!("pos1_layer2_attn_qr");
    let mut index_q = bridge
        .matmul_f16(f16("indexer.attn_q_b.weight"), qr.len() as u32, heads * head_dim, &qr)
        .expect("indexer q");
    bridge.bf16_round(&mut index_q).expect("bf16");
    // 32 heads of 128, at position 1 — the QUERY carries the real position
    // while the key carries the pair's.
    bridge.rope(&mut index_q, head_dim, heads, 1, true, false).expect("q rope");
    bridge.quantize(&mut index_q, head_dim, heads, 2).expect("fp4 e8m0");
    let (n, h) = want(1, "index_q");
    assert_eq!(index_q.len() as u32, n);
    assert_eq!(
        hash(&index_q),
        h,
        "index_q differs: ours {:016x}, his {h:016x}. Note the rope here takes {heads} heads of \
         {head_dim} at position 1, while the KEY was roped at the pair's position 0.",
        hash(&index_q)
    );

    let weights = bridge
        .matmul_f16(f16("indexer.proj.weight"), d, heads, &fixture!("pos1_layer2_attn_norm"))
        .map(|mut v| {
            bridge.bf16_round(&mut v).expect("bf16");
            v
        })
        .expect("indexer weights");
    let (n, h) = want(1, "index_weights");
    assert_eq!(weights.len() as u32, n);
    assert_eq!(
        hash(&weights),
        h,
        "index_weights differs: ours {:016x}, his {h:016x}",
        hash(&weights)
    );

    // The score, against the one published key. The cache row is `index_k`,
    // which the publish gate above matches, so recompute it rather than check
    // in a second copy of the same bytes.
    let index_k = {
        let eps = v41_gpu::EXPECTED.rms_eps;
        let f32t = |name: &str| {
            v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{L}.{name}")).expect("f32")
        };
        let prev_kv = fixture!("pos0_layer2_pool_kv");
        let prev_score = fixture!("pos0_layer2_pool_score");
        let norm1 = fixture!("pos1_layer2_attn_norm");
        let kv1 = bridge
            .matmul_f16(f16("attn_compressor_kv.weight"), d, 512, &norm1)
            .expect("kv");
        let score1 = bridge
            .matmul_f16(f16("attn_compressor_gate.weight"), d, 512, &norm1)
            .expect("score");
        let latent = bridge
            .pool2(&kv1, &score1, &prev_kv, &prev_score, 512, 1)
            .expect("pool2")
            .expect("a pooled row");
        let normed = bridge
            .rms_norm_weight_bf16(&latent, &f32t("attn_compressor_norm.weight"), eps)
            .expect("norm");
        let mut k = bridge
            .matmul_f16(f16("indexer.attn_k.weight"), 512, head_dim, &normed)
            .expect("k");
        bridge.bf16_round(&mut k).expect("bf16");
        k = bridge.rms_norm_weight_bf16(&k, &f32t("indexer.k_norm.weight"), eps).expect("k norm");
        bridge.rope(&mut k, head_dim, 1, 0, true, false).expect("rope");
        bridge.quantize(&mut k, head_dim, 1, 2).expect("fp4");
        k
    };
    assert_eq!(hash(&index_k), want(1, "index_k").1, "the recomputed key is not his");

    // scale = 1 / 64, his literal, and `cache_f16` is false.
    let scores = bridge
        .indexer_score_one(&index_q, &weights, &index_k, 1, heads, head_dim, 1.0 / 64.0, None)
        .expect("his indexer score");
    let (n, h) = want(1, "index_scores");
    assert_eq!(scores.len() as u32, n);
    assert_eq!(
        hash(&scores),
        h,
        "index_scores differs: ours {:016x} ({:?}), his {h:016x}. The scale is his literal 1/64 \
         and the cache is f32-holding-FP4, not f16.",
        hash(&scores),
        scores
    );

    // Anti-vacuity: the per-head weights must be load-bearing, and so must the
    // scale. Neither can be dropped and still reach his bits.
    let flat = vec![1.0f32; heads as usize];
    let with_flat = bridge
        .indexer_score_one(&index_q, &flat, &index_k, 1, heads, head_dim, 1.0 / 64.0, None)
        .expect("score");
    assert_ne!(
        hash(&with_flat),
        hash(&scores),
        "replacing the 32 per-head weights with ones gives the same score, so this gate does \
         not test them"
    );
    let other_scale = bridge
        .indexer_score_one(&index_q, &weights, &index_k, 1, heads, head_dim, 1.0, None)
        .expect("score");
    assert_ne!(
        hash(&other_scale),
        hash(&scores),
        "the scale argument does nothing, so 1/64 is untested"
    );
    // With one key and a positive scale the score is a weighted sum of 32 head
    // dots; print it, because a single number is the whole stage here.
    eprintln!(
        "layer {L} indexer at position 1: index_q {:016x}, weights {:016x}, score {:?} over \
         {} compressed row",
        hash(&index_q),
        hash(&weights),
        scores,
        n
    );
}
