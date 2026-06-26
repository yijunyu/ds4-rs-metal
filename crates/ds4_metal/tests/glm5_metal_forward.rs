//! GLM-5.2 Phase 2c — the GPU-resident streaming forward, end-to-end parity vs
//! the CPU streaming forward on a SMALL synthetic GGUF.
//!
//! Phase 2b validated every GLM kernel in isolation against `glm5_ref`. This
//! test validates the INTEGRATION: it builds a tiny (`DefaultsGlm5::tiny`-shaped)
//! GGUF with real F32 tensor data, then runs BOTH
//!   * `ds4_engine::glm5_stream::forward_last_logits`  (the Phase 1b CPU stream)
//!   * `ds4_metal::glm5_stream_metal::forward_last_logits_metal`  (Phase 2c GPU)
//! on the SAME synthetic model + prompt, and asserts the logits — and the
//! resulting argmax (first-token id) — match. Because both forwards read the
//! same dequantized weights and the only difference is *where the arithmetic
//! runs*, a mismatch is a wiring bug (dequant layout / absorbed-K/V feed / mask /
//! MoE group-select), not a kernel bug. This is the GPU-resident-forward proof
//! the spec asks for, achieved without 202 GB of I/O.
//!
//! macOS only (Metal). On Linux `MetalDispatcher::new()` errors and the test
//! returns early.

use std::path::Path;

use ds4_engine::glm5_ref::{DefaultsGlm5, LayerType};
use ds4_engine::glm5_stream::{
    decode_step, forward_last_logits, generate_greedy, generate_greedy_kv, Glm5KvCache, ShardedGguf,
};

// ───────────────────────── tiny synthetic GGUF ─────────────────────────────

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// small-magnitude weights so the forward stays numerically sane.
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
    }
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}
fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32, n: &mut u64) {
    put_str(b, k);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    *n += 1;
}
fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32, n: &mut u64) {
    put_str(b, k);
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    *n += 1;
}
fn kv_bool(b: &mut Vec<u8>, k: &str, v: bool, n: &mut u64) {
    put_str(b, k);
    b.extend_from_slice(&7u32.to_le_bytes());
    b.push(v as u8);
    *n += 1;
}
fn kv_str(b: &mut Vec<u8>, k: &str, v: &str, n: &mut u64) {
    put_str(b, k);
    b.extend_from_slice(&8u32.to_le_bytes());
    put_str(b, v);
    *n += 1;
}

/// Metadata that makes `from_gguf` reconstruct exactly `DefaultsGlm5::tiny()`'s
/// geometry (with `block_count` = layers + 1 MTP, like the real model).
fn write_meta(b: &mut Vec<u8>, cfg: &DefaultsGlm5) -> u64 {
    let mut n = 0u64;
    kv_str(b, "general.architecture", "glm-dsa", &mut n);
    kv_u32(
        b,
        "glm-dsa.block_count",
        (cfg.num_hidden_layers + 1) as u32,
        &mut n,
    );
    kv_u32(b, "glm-dsa.context_length", 4096, &mut n);
    kv_u32(
        b,
        "glm-dsa.embedding_length",
        cfg.hidden_size as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.feed_forward_length",
        cfg.intermediate_size as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.head_count",
        cfg.num_attention_heads as u32,
        &mut n,
    );
    kv_u32(b, "glm-dsa.attention.head_count_kv", 1, &mut n);
    kv_f32(b, "glm-dsa.rope.freq_base", cfg.rope_theta, &mut n);
    kv_f32(
        b,
        "glm-dsa.attention.layer_norm_rms_epsilon",
        cfg.rms_norm_eps,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.expert_count",
        cfg.n_routed_experts as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.expert_used_count",
        cfg.num_experts_per_tok as u32,
        &mut n,
    );
    kv_u32(b, "glm-dsa.expert_group_count", cfg.n_group as u32, &mut n);
    kv_u32(
        b,
        "glm-dsa.expert_group_used_count",
        cfg.topk_group as u32,
        &mut n,
    );
    kv_u32(b, "glm-dsa.expert_gating_func", 2, &mut n);
    kv_u32(
        b,
        "glm-dsa.attention.key_length",
        (cfg.kv_lora_rank + cfg.qk_rope_head_dim) as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.value_length",
        cfg.kv_lora_rank as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.leading_dense_block_count",
        cfg.first_k_dense_replace as u32,
        &mut n,
    );
    kv_u32(b, "glm-dsa.vocab_size", cfg.vocab_size as u32, &mut n);
    kv_u32(
        b,
        "glm-dsa.attention.q_lora_rank",
        cfg.q_lora_rank as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.kv_lora_rank",
        cfg.kv_lora_rank as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.key_length_mla",
        (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.value_length_mla",
        cfg.v_head_dim as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.expert_feed_forward_length",
        cfg.moe_intermediate_size as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.expert_shared_count",
        cfg.n_shared_experts as u32,
        &mut n,
    );
    kv_f32(
        b,
        "glm-dsa.expert_weights_scale",
        cfg.routed_scaling_factor,
        &mut n,
    );
    kv_bool(b, "glm-dsa.expert_weights_norm", cfg.norm_topk_prob, &mut n);
    kv_u32(
        b,
        "glm-dsa.rope.dimension_count",
        cfg.qk_rope_head_dim as u32,
        &mut n,
    );
    kv_u32(b, "glm-dsa.nextn_predict_layers", 1, &mut n);
    kv_u32(
        b,
        "glm-dsa.attention.indexer.head_count",
        cfg.index_n_heads as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.indexer.key_length",
        cfg.index_head_dim as u32,
        &mut n,
    );
    kv_u32(
        b,
        "glm-dsa.attention.indexer.top_k",
        cfg.index_topk as u32,
        &mut n,
    );
    n
}

/// Per-layer tensor (name-suffix, GGUF dims fastest-first, element count) for
/// the tiny config. The 2-D weight `[out,in]` is stored GGUF-style `[in,out]`;
/// element COUNT is all the forward needs for the 2-D ones (it reads them flat as
/// `[out,in]` row-major). The 3-D k_b/v_b carry real fastest-first dims because
/// `make_indexer3` reads them.
fn layer_tensors(cfg: &DefaultsGlm5, moe: bool) -> Vec<(String, Vec<u64>)> {
    let h = cfg.hidden_size as u64;
    let ql = cfg.q_lora_rank as u64;
    let kvl = cfg.kv_lora_rank as u64;
    let qhd = cfg.q_head_dim() as u64;
    let nh = cfg.num_attention_heads as u64;
    let qkn = cfg.qk_nope_head_dim as u64;
    let qkr = cfg.qk_rope_head_dim as u64;
    let vhd = cfg.v_head_dim as u64;
    let inter = cfg.intermediate_size as u64;
    let minter = cfg.moe_intermediate_size as u64;
    let nexp = cfg.n_routed_experts as u64;
    let ihd = cfg.index_head_dim as u64;
    let inh = cfg.index_n_heads as u64;
    let mut v: Vec<(String, Vec<u64>)> = vec![
        ("attn_norm.weight".into(), vec![h]),
        ("attn_q_a.weight".into(), vec![h, ql]),
        ("attn_q_a_norm.weight".into(), vec![ql]),
        ("attn_q_b.weight".into(), vec![ql, nh * qhd]),
        ("attn_kv_a_mqa.weight".into(), vec![h, kvl + qkr]),
        ("attn_kv_a_norm.weight".into(), vec![kvl]),
        // 3-D: [qk_nope, kv_lora, nh] fastest-first (make_indexer3 reads these).
        ("attn_k_b.weight".into(), vec![qkn, kvl, nh]),
        // 3-D: [kv_lora, vhd, nh] fastest-first.
        ("attn_v_b.weight".into(), vec![kvl, vhd, nh]),
        ("attn_output.weight".into(), vec![nh * vhd, h]),
        ("indexer.attn_q_b.weight".into(), vec![ql, inh * ihd]),
        ("indexer.attn_k.weight".into(), vec![h, ihd]),
        ("indexer.k_norm.weight".into(), vec![ihd]),
        ("indexer.k_norm.bias".into(), vec![ihd]),
        ("indexer.proj.weight".into(), vec![h, inh]),
        ("ffn_norm.weight".into(), vec![h]),
    ];
    if moe {
        v.extend([
            ("ffn_gate_inp.weight".into(), vec![h, nexp]),
            ("exp_probs_b.bias".into(), vec![nexp]),
            ("ffn_gate_exps.weight".into(), vec![h, minter, nexp]),
            ("ffn_up_exps.weight".into(), vec![h, minter, nexp]),
            ("ffn_down_exps.weight".into(), vec![minter, h, nexp]),
            ("ffn_gate_shexp.weight".into(), vec![h, minter]),
            ("ffn_up_shexp.weight".into(), vec![h, minter]),
            ("ffn_down_shexp.weight".into(), vec![minter, h]),
        ]);
    } else {
        v.extend([
            ("ffn_gate.weight".into(), vec![h, inter]),
            ("ffn_up.weight".into(), vec![h, inter]),
            ("ffn_down.weight".into(), vec![inter, h]),
        ]);
    }
    v
}

/// Build a complete tiny GGUF (header + index + F32 data region) with random
/// small weights. Returns the bytes. Layers `0..first_k_dense_replace` are
/// dense; the rest MoE; plus one trailing MTP layer (`blk.{L}.nextn.eh_proj`).
fn build_tiny_gguf(cfg: &DefaultsGlm5) -> Vec<u8> {
    let mut rng = Rng(0xA5A5_1234_DEAD_BEEF);
    // collect all tensors with their data.
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let push = |name: String,
                dims: Vec<u64>,
                rng: &mut Rng,
                out: &mut Vec<(String, Vec<u64>, Vec<f32>)>| {
        let n: u64 = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        out.push((name, dims, data));
    };
    let h = cfg.hidden_size as u64;
    let vocab = cfg.vocab_size as u64;
    push(
        "token_embd.weight".into(),
        vec![h, vocab],
        &mut rng,
        &mut tensors,
    );
    push(
        "output.weight".into(),
        vec![h, vocab],
        &mut rng,
        &mut tensors,
    );
    push("output_norm.weight".into(), vec![h], &mut rng, &mut tensors);
    let n_layers = cfg.num_hidden_layers;
    for l in 0..n_layers {
        let moe = l >= cfg.first_k_dense_replace;
        for (suf, dims) in layer_tensors(cfg, moe) {
            push(format!("blk.{l}.{suf}"), dims, &mut rng, &mut tensors);
        }
    }
    // trailing MTP layer L = n_layers: full MoE block + nextn.eh_proj (the
    // sentinel the forward stops before).
    let mtp = n_layers;
    for (suf, dims) in layer_tensors(cfg, true) {
        push(format!("blk.{mtp}.{suf}"), dims, &mut rng, &mut tensors);
    }
    push(
        format!("blk.{mtp}.nextn.eh_proj.weight"),
        vec![h, h],
        &mut rng,
        &mut tensors,
    );

    // metadata
    let mut meta = Vec::new();
    let n_meta = write_meta(&mut meta, cfg);

    // tensor index: assign sequential 32-aligned offsets in the data region.
    let mut tbody = Vec::new();
    let mut data_offsets: Vec<u64> = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for (name, dims, data) in &tensors {
        put_str(&mut tbody, name);
        tbody.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            tbody.extend_from_slice(&d.to_le_bytes());
        }
        tbody.extend_from_slice(&0u32.to_le_bytes()); // GgmlType::F32
        tbody.extend_from_slice(&cursor.to_le_bytes());
        data_offsets.push(cursor);
        let bytes = (data.len() * 4) as u64;
        cursor += bytes;
        // align next tensor to 32 within the data region.
        cursor = (cursor + 31) / 32 * 32;
    }
    let data_region_len = cursor;

    // assemble: magic, version, n_tensors, n_meta, meta, tbody, pad, data.
    let mut b = Vec::new();
    b.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&n_meta.to_le_bytes());
    b.extend_from_slice(&meta);
    b.extend_from_slice(&tbody);
    // pad to 32 so tensor_data_offset is aligned (matches GgufFile::open).
    while b.len() % 32 != 0 {
        b.push(0);
    }
    let data_base = b.len();
    b.resize(data_base + data_region_len as usize, 0);
    for ((_, _, data), off) in tensors.iter().zip(&data_offsets) {
        let start = data_base + *off as usize;
        for (i, &x) in data.iter().enumerate() {
            b[start + i * 4..start + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    b
}

fn write_temp(bytes: &[u8], tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let uniq = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "glm52_p2c_{tag}_{}_{uniq}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0, f32::max)
}
fn argmax(v: &[f32]) -> usize {
    let mut bi = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

/// Run the GPU-resident forward vs the CPU stream forward on a tiny synthetic
/// GLM-5.2 (all 6 layers, dense+MoE, indexer active because seq>index_topk).
#[test]
fn glm5_metal_forward_matches_cpu_stream_tiny() {
    let Some(d) = (match ds4_metal::MetalDispatcher::new() {
        Ok(d) => Some(d),
        Err(_) => {
            eprintln!("[skip] no Metal device");
            None
        }
    }) else {
        return;
    };

    // tiny config, but force the indexer to ACTIVATE: index_topk small so seq
    // exceeds it (the real needle prompt has seq < prod index_topk → indexer
    // inactive, but we WANT to exercise the GPU indexer+top-k wiring here).
    let mut cfg = DefaultsGlm5::tiny();
    cfg.index_topk = 4;
    // all-Full schedule for the real-model parity; but also test Shared reuse by
    // mixing. tiny() already gives FSFSFS via with_indexer_schedule-style string.
    // Keep tiny()'s indexer_types (FSFSFS) to exercise BOTH Full and Shared.
    assert!(cfg
        .indexer_types
        .iter()
        .any(|t| matches!(t, LayerType::Full)));
    assert!(cfg
        .indexer_types
        .iter()
        .any(|t| matches!(t, LayerType::Shared)));

    let bytes = build_tiny_gguf(&cfg);
    let p = write_temp(&bytes, "fwd");
    let g = ShardedGguf::open(Path::new(&p)).unwrap();
    let _ = std::fs::remove_file(&p);

    // seq = 7 > index_topk(4) so indexer_stream/indexer_metal RUN (and produce a
    // sparse mask), exercising the genuinely-new GPU score+top-k path.
    let tokens: Vec<usize> = vec![3, 17, 42, 8, 99, 5, 200];
    assert!(
        tokens.len() > cfg.index_topk,
        "need seq>index_topk to exercise indexer"
    );

    let cpu = forward_last_logits(&tokens, &cfg, &g, false).unwrap();
    let gpu = ds4_metal::glm5_stream_metal::forward_last_logits_metal(&tokens, &cfg, &g, &d, false)
        .unwrap();

    assert_eq!(cpu.len(), gpu.len(), "logit vector length");
    let md = max_abs_diff(&cpu, &gpu);
    let scale = cpu.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let rel = md / scale;
    let cpu_am = argmax(&cpu);
    let gpu_am = argmax(&gpu);
    println!(
        "GLM5 GPU-resident forward vs CPU stream (tiny, seq={}): max|diff|={md:.3e} rel={rel:.3e} argmax cpu={cpu_am} gpu={gpu_am}",
        tokens.len()
    );
    assert_eq!(
        cpu_am, gpu_am,
        "first-token argmax must match (cpu={cpu_am} gpu={gpu_am})"
    );
    assert!(
        rel <= 2e-4,
        "GPU forward rel|diff| {rel} > 2e-4 (abs {md}) — wiring bug"
    );
}

/// Same, but with the indexer INACTIVE (seq <= index_topk) — the exact regime of
/// the real 56-token needle prompt (prod index_topk=2048 >> 56), so this proves
/// the dense-causal attention path that the real first-token actually takes.
#[test]
fn glm5_metal_forward_matches_cpu_stream_dense_causal() {
    let Some(d) = (match ds4_metal::MetalDispatcher::new() {
        Ok(d) => Some(d),
        Err(_) => return,
    }) else {
        return;
    };
    let mut cfg = DefaultsGlm5::tiny();
    cfg.index_topk = 64; // > seq → indexer returns None → dense causal mask
    let bytes = build_tiny_gguf(&cfg);
    let p = write_temp(&bytes, "dense");
    let g = ShardedGguf::open(Path::new(&p)).unwrap();
    let _ = std::fs::remove_file(&p);

    let tokens: Vec<usize> = vec![11, 22, 33, 44, 55]; // seq=5 < index_topk
    let cpu = forward_last_logits(&tokens, &cfg, &g, false).unwrap();
    let gpu = ds4_metal::glm5_stream_metal::forward_last_logits_metal(&tokens, &cfg, &g, &d, false)
        .unwrap();
    let md = max_abs_diff(&cpu, &gpu);
    let scale = cpu.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let rel = md / scale;
    println!(
        "GLM5 GPU-resident forward (DENSE causal, seq={}): max|diff|={md:.3e} rel={rel:.3e} argmax cpu={} gpu={}",
        tokens.len(), argmax(&cpu), argmax(&gpu)
    );
    assert_eq!(
        argmax(&cpu),
        argmax(&gpu),
        "dense-causal first-token argmax mismatch"
    );
    assert!(
        rel <= 2e-4,
        "dense-causal rel|diff| {rel} > 2e-4 (abs {md})"
    );
}

// ───────────────────────── Phase 2d: KV-cache decode ────────────────────────
//
// The Phase 2d deliverable: a multi-token DECODE LOOP with a growing full-KV
// cache, validated three ways on the tiny synthetic GGUF:
//   (1) CPU recompute oracle (generate_greedy)   — ground truth.
//   (2) CPU KV-cache decode (generate_greedy_kv)  — must MATCH (1) token-for-token.
//   (3) GPU KV-cache decode (generate_greedy_kv_metal) — must MATCH (2)/(1).
// (1)==(2) proves the cache plumbing is correct independent of the GPU; (2)==(3)
// proves the GPU wiring. Both regimes (indexer ACTIVE and dense-causal, the real
// needle path) are exercised. The prefill-then-first-token logit also matches
// `forward_last_logits` (the Step C forward) at f32 round-off.

/// CPU KV-cache decode == CPU recompute oracle, on the indexer-ACTIVE regime.
/// No Metal needed — proves the cache + decode loop are correct on their own.
#[test]
fn glm5_kv_decode_cpu_matches_recompute_oracle() {
    let mut cfg = DefaultsGlm5::tiny();
    cfg.index_topk = 4; // small → indexer activates as the context grows past 4.
    let bytes = build_tiny_gguf(&cfg);
    let p = write_temp(&bytes, "kvcpu");
    let g = ShardedGguf::open(Path::new(&p)).unwrap();
    let _ = std::fs::remove_file(&p);

    let prompt: Vec<usize> = vec![3, 17, 42, 8, 99, 5, 200];
    let n_new = 6;
    let oracle = generate_greedy(&prompt, n_new, &cfg, &g, false).unwrap();
    let kv = generate_greedy_kv(&prompt, n_new, &cfg, &g, false).unwrap();
    println!("GLM5 KV-decode CPU: oracle={oracle:?} kv={kv:?}");
    assert_eq!(
        oracle, kv,
        "CPU KV-cache decode sequence must match the recompute oracle token-for-token"
    );
    assert_eq!(kv.len(), n_new);
}

/// GPU KV-cache decode == CPU KV decode == recompute oracle, indexer ACTIVE.
#[test]
fn glm5_kv_decode_gpu_matches_cpu_indexer_active() {
    let Some(d) = (match ds4_metal::MetalDispatcher::new() {
        Ok(d) => Some(d),
        Err(_) => {
            eprintln!("[skip] no Metal device");
            None
        }
    }) else {
        return;
    };
    let mut cfg = DefaultsGlm5::tiny();
    cfg.index_topk = 4;
    let bytes = build_tiny_gguf(&cfg);
    let p = write_temp(&bytes, "kvgpu_idx");
    let g = ShardedGguf::open(Path::new(&p)).unwrap();
    let _ = std::fs::remove_file(&p);

    let prompt: Vec<usize> = vec![3, 17, 42, 8, 99, 5, 200];
    let n_new = 6;
    let oracle = generate_greedy(&prompt, n_new, &cfg, &g, false).unwrap();
    let cpu_kv = generate_greedy_kv(&prompt, n_new, &cfg, &g, false).unwrap();
    let gpu_kv =
        ds4_metal::glm5_stream_metal::generate_greedy_kv_metal(&prompt, n_new, &cfg, &g, &d, false)
            .unwrap();
    println!(
        "GLM5 KV-decode (indexer active): oracle={oracle:?} cpu_kv={cpu_kv:?} gpu_kv={gpu_kv:?}"
    );
    assert_eq!(oracle, cpu_kv, "CPU KV vs recompute oracle");
    assert_eq!(cpu_kv, gpu_kv, "GPU KV-cache decode vs CPU KV-cache decode");
}

/// GPU KV-cache decode in the DENSE-CAUSAL regime (indexer inactive) — the exact
/// path the real 56-token needle prompt takes (prod index_topk=2048 >> ctx). Also
/// checks the prefill+first-token logits match `forward_last_logits` (Step C).
#[test]
fn glm5_kv_decode_gpu_matches_cpu_dense_causal() {
    let Some(d) = (match ds4_metal::MetalDispatcher::new() {
        Ok(d) => Some(d),
        Err(_) => return,
    }) else {
        return;
    };
    let mut cfg = DefaultsGlm5::tiny();
    cfg.index_topk = 4096; // >> ctx → indexer inactive → dense causal (needle path).
    let bytes = build_tiny_gguf(&cfg);
    let p = write_temp(&bytes, "kvgpu_dense");
    let g = ShardedGguf::open(Path::new(&p)).unwrap();
    let _ = std::fs::remove_file(&p);

    let prompt: Vec<usize> = vec![11, 22, 33, 44, 55];
    let n_new = 8;

    // first-token consistency: the KV prefill's last-token logits == the Step C
    // full-recompute forward over the same prompt (both = the same math).
    let recompute_logits = forward_last_logits(&prompt, &cfg, &g, false).unwrap();
    let mut cache = Glm5KvCache::new(ds4_engine::glm5_stream::n_transformer_layers(&cfg, &g));
    let mut kv_logits = Vec::new();
    for &tok in &prompt {
        kv_logits = decode_step(tok, &cfg, &g, &mut cache).unwrap();
    }
    let md = max_abs_diff(&recompute_logits, &kv_logits);
    let scale = recompute_logits
        .iter()
        .map(|v| v.abs())
        .fold(1.0f32, f32::max);
    println!(
        "GLM5 KV prefill last-token vs recompute forward: max|diff|={md:.3e} rel={:.3e}",
        md / scale
    );
    assert!(
        md / scale <= 2e-4,
        "KV prefill logits diverge from recompute forward"
    );
    assert_eq!(
        argmax(&recompute_logits),
        argmax(&kv_logits),
        "first-token argmax must match the Step C forward"
    );

    let oracle = generate_greedy(&prompt, n_new, &cfg, &g, false).unwrap();
    let cpu_kv = generate_greedy_kv(&prompt, n_new, &cfg, &g, false).unwrap();
    let gpu_kv =
        ds4_metal::glm5_stream_metal::generate_greedy_kv_metal(&prompt, n_new, &cfg, &g, &d, false)
            .unwrap();
    println!(
        "GLM5 KV-decode (dense causal): oracle={oracle:?} cpu_kv={cpu_kv:?} gpu_kv={gpu_kv:?}"
    );
    assert_eq!(oracle, cpu_kv, "CPU KV vs recompute oracle (dense causal)");
    assert_eq!(cpu_kv, gpu_kv, "GPU KV vs CPU KV (dense causal)");
}
