//! GLM-5.2 GGUF-loading port validation (no full weights needed).
//!
//! Builds a synthetic GGUF carrying the **real** `unsloth/GLM-5.2-GGUF`
//! (architecture `glm-dsa`) metadata KV and the **real** tensor-name scheme
//! (recovered by range-GETting the shard headers of `GLM-5.2-UD-IQ1_S`), then
//! asserts:
//!
//!   1. EVERY tensor classifies to a concrete role — none silently falls
//!      through to `"other"`.
//!   2. `DefaultsGlm5::from_gguf` extracts a config that matches the published
//!      GLM-5.2 spec (theta=8e6 interleaved RoPE, index_topk=2048 / 32 idx-heads
//!      / idx-head_dim=128, kv_lora_rank=512, q_lora_rank=2048, qk_nope=192 /
//!      qk_rope=64 / v_head=256, 64 heads, 256 routed / top-8 + 1 shared, first
//!      3 dense, sigmoid + noaux_tc + 2.5 scale + topk-norm).
//!   3. The cross-layer indexer Full/Shared schedule derives correctly.
//!
//! This proves GLM-5.2 GGUFs load on the ds4_engine CPU path without the ~226 GB
//! download. Real metadata source: the header dump in the Phase-1 memory note.

use ds4_engine::gguf::{classify_tensor, GgufFile};
use ds4_engine::glm5_ref::{DefaultsGlm5, LayerType, RopeConvention, ScoringFunc};

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}
fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
    put_str(b, k);
    b.extend_from_slice(&4u32.to_le_bytes()); // GgufType::U32
    b.extend_from_slice(&v.to_le_bytes());
}
fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
    put_str(b, k);
    b.extend_from_slice(&6u32.to_le_bytes()); // GgufType::F32
    b.extend_from_slice(&v.to_le_bytes());
}
fn kv_bool(b: &mut Vec<u8>, k: &str, v: bool) {
    put_str(b, k);
    b.extend_from_slice(&7u32.to_le_bytes()); // GgufType::Bool
    b.push(v as u8);
}
fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
    put_str(b, k);
    b.extend_from_slice(&8u32.to_le_bytes()); // GgufType::String
    put_str(b, v);
}

/// The real `glm-dsa.*` metadata KV (values verbatim from the IQ1_S header).
fn write_glm52_meta(b: &mut Vec<u8>) -> u64 {
    let mut n: u64 = 0;
    macro_rules! u32m {
        ($k:expr,$v:expr) => {{
            kv_u32(b, $k, $v);
            n += 1;
        }};
    }
    macro_rules! f32m {
        ($k:expr,$v:expr) => {{
            kv_f32(b, $k, $v);
            n += 1;
        }};
    }
    kv_str(b, "general.architecture", "glm-dsa");
    n += 1;
    u32m!("glm-dsa.block_count", 79);
    u32m!("glm-dsa.context_length", 1_048_576);
    u32m!("glm-dsa.embedding_length", 6144);
    u32m!("glm-dsa.feed_forward_length", 12288);
    u32m!("glm-dsa.attention.head_count", 64);
    u32m!("glm-dsa.attention.head_count_kv", 1);
    f32m!("glm-dsa.rope.freq_base", 8_000_000.0);
    f32m!("glm-dsa.attention.layer_norm_rms_epsilon", 1e-5);
    u32m!("glm-dsa.expert_count", 256);
    u32m!("glm-dsa.expert_used_count", 8);
    u32m!("glm-dsa.expert_group_count", 1);
    u32m!("glm-dsa.expert_group_used_count", 1);
    u32m!("glm-dsa.expert_gating_func", 2); // sigmoid
    u32m!("glm-dsa.attention.key_length", 576);
    u32m!("glm-dsa.attention.value_length", 512);
    u32m!("glm-dsa.leading_dense_block_count", 3);
    u32m!("glm-dsa.vocab_size", 154_880);
    u32m!("glm-dsa.attention.q_lora_rank", 2048);
    u32m!("glm-dsa.attention.kv_lora_rank", 512);
    u32m!("glm-dsa.attention.key_length_mla", 256);
    u32m!("glm-dsa.attention.value_length_mla", 256);
    u32m!("glm-dsa.expert_feed_forward_length", 2048);
    u32m!("glm-dsa.expert_shared_count", 1);
    f32m!("glm-dsa.expert_weights_scale", 2.5);
    kv_bool(b, "glm-dsa.expert_weights_norm", true);
    n += 1;
    u32m!("glm-dsa.rope.dimension_count", 64);
    u32m!("glm-dsa.nextn_predict_layers", 1);
    u32m!("glm-dsa.attention.indexer.head_count", 32);
    u32m!("glm-dsa.attention.indexer.key_length", 128);
    u32m!("glm-dsa.attention.indexer.top_k", 2048);
    n
}

/// One tensor-info entry. Dims/type/offset are arbitrary (the loader only parses
/// the index; it never reads the data region in this test), except where
/// `from_gguf` reads a tensor dim (`attn_k_b` dim[0] → qk_nope).
fn put_tensor(b: &mut Vec<u8>, name: &str, dims: &[u64]) {
    put_str(b, name);
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&0u32.to_le_bytes()); // GgmlType::F32 (irrelevant here)
    b.extend_from_slice(&0u64.to_le_bytes()); // offset
}

/// The real GLM-5.2 per-layer tensor suffix set (from the shard headers).
/// `attn_k_b` carries its real shape so `from_gguf` recovers qk_nope=192.
const DENSE_SUFFIXES: &[(&str, &[u64])] = &[
    ("attn_norm.weight", &[6144]),
    ("attn_q_a.weight", &[6144, 2048]),
    ("attn_q_a_norm.weight", &[2048]),
    ("attn_q_b.weight", &[2048, 16384]),
    ("attn_kv_a_mqa.weight", &[6144, 576]),
    ("attn_kv_a_norm.weight", &[512]),
    ("attn_k_b.weight", &[192, 512, 64]),
    ("attn_v_b.weight", &[512, 256, 64]),
    ("attn_output.weight", &[16384, 6144]),
    ("indexer.attn_q_b.weight", &[2048, 4096]),
    ("indexer.attn_k.weight", &[6144, 128]),
    ("indexer.k_norm.weight", &[128]),
    ("indexer.k_norm.bias", &[128]),
    ("indexer.proj.weight", &[6144, 32]),
    ("ffn_norm.weight", &[6144]),
    // dense FFN (layers 0..2)
    ("ffn_gate.weight", &[6144, 12288]),
    ("ffn_up.weight", &[6144, 12288]),
    ("ffn_down.weight", &[12288, 6144]),
];

const MOE_SUFFIXES: &[(&str, &[u64])] = &[
    ("attn_norm.weight", &[6144]),
    ("attn_q_a.weight", &[6144, 2048]),
    ("attn_q_a_norm.weight", &[2048]),
    ("attn_q_b.weight", &[2048, 16384]),
    ("attn_kv_a_mqa.weight", &[6144, 576]),
    ("attn_kv_a_norm.weight", &[512]),
    ("attn_k_b.weight", &[192, 512, 64]),
    ("attn_v_b.weight", &[512, 256, 64]),
    ("attn_output.weight", &[16384, 6144]),
    ("indexer.attn_q_b.weight", &[2048, 4096]),
    ("indexer.attn_k.weight", &[6144, 128]),
    ("indexer.k_norm.weight", &[128]),
    ("indexer.k_norm.bias", &[128]),
    ("indexer.proj.weight", &[6144, 32]),
    ("ffn_norm.weight", &[6144]),
    // MoE FFN (layers 3..78)
    ("ffn_gate_inp.weight", &[6144, 256]),
    ("exp_probs_b.bias", &[256]),
    ("ffn_gate_exps.weight", &[6144, 2048, 256]),
    ("ffn_up_exps.weight", &[6144, 2048, 256]),
    ("ffn_down_exps.weight", &[2048, 6144, 256]),
    ("ffn_gate_shexp.weight", &[6144, 2048]),
    ("ffn_up_shexp.weight", &[6144, 2048]),
    ("ffn_down_shexp.weight", &[2048, 6144]),
];

const MTP_SUFFIXES: &[(&str, &[u64])] = &[
    ("nextn.eh_proj.weight", &[12288, 6144]),
    ("nextn.enorm.weight", &[6144]),
    ("nextn.hnorm.weight", &[6144]),
    ("nextn.shared_head_norm.weight", &[6144]),
];

/// Build a header-only GGUF with the full real tensor-name scheme: globals +
/// dense layers 0..2 + a representative MoE layer 3 + the MTP layer 78 (which
/// carries both a full MoE block AND the nextn.* tensors).
fn build_glm52_gguf() -> Vec<u8> {
    let mut tensors: Vec<(String, Vec<u64>)> = Vec::new();
    tensors.push(("token_embd.weight".into(), vec![6144, 154_880]));
    tensors.push(("output.weight".into(), vec![6144, 154_880]));
    tensors.push(("output_norm.weight".into(), vec![6144]));
    for l in 0..=2 {
        for (s, d) in DENSE_SUFFIXES {
            tensors.push((format!("blk.{l}.{s}"), d.to_vec()));
        }
    }
    for (s, d) in MOE_SUFFIXES {
        tensors.push((format!("blk.3.{s}"), d.to_vec()));
    }
    // MTP layer 78 = full MoE block + nextn.*
    for (s, d) in MOE_SUFFIXES {
        tensors.push((format!("blk.78.{s}"), d.to_vec()));
    }
    for (s, d) in MTP_SUFFIXES {
        tensors.push((format!("blk.78.{s}"), d.to_vec()));
    }

    let mut meta = Vec::new();
    let n_meta = write_glm52_meta(&mut meta);

    let mut tbody = Vec::new();
    for (name, dims) in &tensors {
        put_tensor(&mut tbody, name, dims);
    }

    let mut b = Vec::new();
    b.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    b.extend_from_slice(&3u32.to_le_bytes()); // version
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&n_meta.to_le_bytes());
    b.extend_from_slice(&meta);
    b.extend_from_slice(&tbody);
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b
}

fn open_synthetic() -> GgufFile {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let uniq = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "glm52_phase1_load_{}_{uniq}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, build_glm52_gguf()).unwrap();
    let g = GgufFile::open(&p).unwrap();
    let _ = std::fs::remove_file(&p);
    g
}

#[test]
fn every_glm52_tensor_classifies_to_a_real_role() {
    let g = open_synthetic();
    let mut unclassified = Vec::new();
    for t in &g.tensors {
        let role = classify_tensor(&t.name);
        if role == "other" {
            unclassified.push(t.name.clone());
        }
    }
    assert!(
        unclassified.is_empty(),
        "these GLM-5.2 tensors fell through to \"other\": {unclassified:?}"
    );
}

#[test]
fn glm52_tensor_names_map_to_expected_roles() {
    // The roles that DIFFER from / are new vs the DS4 scheme.
    assert_eq!(classify_tensor("blk.0.attn_kv_a_mqa.weight"), "mla_kv_a");
    assert_eq!(classify_tensor("blk.0.attn_k_b.weight"), "mla_k_b");
    assert_eq!(classify_tensor("blk.0.attn_v_b.weight"), "mla_v_b");
    assert_eq!(
        classify_tensor("blk.0.indexer.attn_q_b.weight"),
        "indexer_attn_q_b"
    );
    assert_eq!(
        classify_tensor("blk.0.indexer.attn_k.weight"),
        "indexer_attn_k"
    );
    assert_eq!(
        classify_tensor("blk.0.indexer.k_norm.weight"),
        "indexer_k_norm"
    );
    assert_eq!(
        classify_tensor("blk.0.indexer.k_norm.bias"),
        "indexer_k_norm_bias"
    );
    assert_eq!(classify_tensor("blk.0.indexer.proj.weight"), "indexer_proj");
    assert_eq!(classify_tensor("blk.3.exp_probs_b.bias"), "moe_router_bias");
    assert_eq!(
        classify_tensor("blk.78.nextn.eh_proj.weight"),
        "mtp_eh_proj"
    );
    assert_eq!(classify_tensor("blk.78.nextn.enorm.weight"), "mtp_enorm");
    assert_eq!(classify_tensor("blk.78.nextn.hnorm.weight"), "mtp_hnorm");
    assert_eq!(
        classify_tensor("blk.78.nextn.shared_head_norm.weight"),
        "mtp_shared_head_norm"
    );
    // Existing DS4 roles still resolve for the shared names.
    assert_eq!(
        classify_tensor("blk.3.ffn_gate_exps.weight"),
        "moe_gate_experts"
    );
    assert_eq!(classify_tensor("blk.3.ffn_gate_inp.weight"), "moe_router");
    assert_eq!(classify_tensor("blk.0.ffn_gate.weight"), "ffn_gate_dense");
}

#[test]
fn from_gguf_matches_glm52_spec() {
    let g = open_synthetic();
    let cfg = DefaultsGlm5::from_gguf(&g).expect("from_gguf");

    assert_eq!(cfg.vocab_size, 154_880);
    assert_eq!(cfg.hidden_size, 6144);
    assert_eq!(cfg.num_hidden_layers, 79);
    assert_eq!(cfg.num_attention_heads, 64);
    assert_eq!(cfg.q_lora_rank, 2048);
    assert_eq!(cfg.kv_lora_rank, 512);
    assert_eq!(cfg.qk_nope_head_dim, 192, "from attn_k_b dim[0]");
    assert_eq!(cfg.qk_rope_head_dim, 64, "rope.dimension_count");
    assert_eq!(cfg.v_head_dim, 256);
    assert_eq!(cfg.q_head_dim(), 256, "qk_nope+qk_rope");

    assert_eq!(cfg.intermediate_size, 12288);
    assert_eq!(cfg.moe_intermediate_size, 2048);
    assert_eq!(cfg.n_routed_experts, 256);
    assert_eq!(cfg.n_shared_experts, 1);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.n_group, 1);
    assert_eq!(cfg.topk_group, 1);
    assert_eq!(cfg.first_k_dense_replace, 3);
    assert_eq!(cfg.routed_scaling_factor, 2.5);
    assert!(cfg.norm_topk_prob);
    assert_eq!(cfg.scoring_func, ScoringFunc::Sigmoid);

    assert_eq!(cfg.index_n_heads, 32);
    assert_eq!(cfg.index_head_dim, 128);
    assert_eq!(cfg.index_topk, 2048);

    assert_eq!(cfg.rope_theta, 8_000_000.0);
    assert_eq!(cfg.rope_convention, RopeConvention::Interleaved);
    assert_eq!(cfg.rms_norm_eps, 1e-5);

    // Default schedule: weights present for every layer → all Full.
    assert_eq!(cfg.indexer_types.len(), 79);
    assert!(cfg.indexer_types.iter().all(|t| *t == LayerType::Full));
}

#[test]
fn indexer_schedule_derives_correctly() {
    let g = open_synthetic();
    let cfg = DefaultsGlm5::from_gguf(&g)
        .unwrap()
        .with_indexer_schedule(4); // Full every 4th layer
    let full: Vec<usize> = cfg
        .indexer_types
        .iter()
        .enumerate()
        .filter(|(_, t)| **t == LayerType::Full)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(&full[..4], &[0, 4, 8, 12]);
    // Shared in between.
    assert_eq!(cfg.indexer_types[1], LayerType::Shared);
    assert_eq!(cfg.indexer_types[3], LayerType::Shared);
    // freq=1 → all Full (no sharing).
    let cfg1 = DefaultsGlm5::from_gguf(&g)
        .unwrap()
        .with_indexer_schedule(1);
    assert!(cfg1.indexer_types.iter().all(|t| *t == LayerType::Full));
}
