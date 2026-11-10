//! Per-lane HC weighting, which layer 0 cannot test.
//!
//! `v41_bridge_stages` records the limit: at layer 0 the residual is four
//! IDENTICAL copies of the embedding row, so `ds4_gpu_hc_weighted_sum_tensor`
//! collapses to `x * sum(gates)` and a probe of `{0.25, 0.25, 0.25, 0.25}`
//! reproduces the answer exactly. Layer 0 pins the gate SUM and nothing about
//! which lane gets which weight. On top of that, layer 0's `pre` is the
//! graph's seed `{1, 0, 0, 0}`, so three of the four weights are zero there.
//!
//! Layer 2 has neither problem. Its input residual is layer 1's output, whose
//! four lanes genuinely differ, and its `pre` is layer 1's `ffn_split` —
//! measured here as {0.686, 0.123, 0.0249, 0.00218}, four distinct non-zero
//! weights that do not sum to 1. So this file closes the recorded limit:
//! permuting the weights must change the answer, and it does.
//!
//! The chain ends at `attn_norm`, which `v41_index` separately checks in as the
//! input its own gates start from, so the two files meet at a value both
//! compare against the reference.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::V41Bridge;
use ds4_metal::v41_gpu::{self, V41Shape};

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");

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

fn want(layer: u32, stage: &str) -> (u32, u64) {
    stage_row(0, layer, stage).unwrap_or_else(|| panic!("no {stage} row at layer {layer}"))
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

fn layer1_residual() -> Vec<f32> {
    floats(include_bytes!("v41_ref/index/pos0_layer1_residual.f32"))
}

fn layer2_pre() -> Vec<f32> {
    floats(include_bytes!("v41_ref/index/pos0_layer2_pre.f32"))
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The premise: at layer 2 the lanes differ and the gates differ, and at layer
/// 0 neither does. If this ever stops holding, every per-lane claim below is
/// back to being untested and the test should say so rather than pass.
#[test]
fn layer_2_has_the_distinct_lanes_and_gates_layer_0_lacks() {
    let r = layer1_residual();
    let pre = layer2_pre();
    assert_eq!(r.len(), 20480, "the residual is not 4 x 5120");
    assert_eq!(hash(&r), want(1, "residual").1, "the checked-in residual is not layer 1's row");
    assert_eq!(pre.len(), 4);
    assert_eq!(hash(&pre), want(2, "pre").1, "the checked-in pre is not layer 2's row");

    // The four lanes must differ from each other.
    let lane = |j: usize| &r[j * 5120..(j + 1) * 5120];
    for a in 0..4 {
        for b in (a + 1)..4 {
            assert_ne!(
                hash(lane(a)),
                hash(lane(b)),
                "lanes {a} and {b} of layer 1's residual are identical, which is the layer-0 \
                 degeneracy this file exists to escape"
            );
        }
    }
    // And so must the four gates, none of them zero.
    for a in 0..4 {
        assert!(pre[a].abs() > 1e-6, "gate {a} is {} , effectively zero", pre[a]);
        for b in (a + 1)..4 {
            assert_ne!(pre[a], pre[b], "gates {a} and {b} are equal");
        }
    }
    let sum: f32 = pre.iter().sum();
    assert!(
        (sum - 1.0).abs() > 0.05,
        "the four gates sum to {sum}, close enough to 1 that `x * sum(gates)` would be hard to \
         tell from a real weighted sum"
    );
    eprintln!("layer 2 pre = {pre:?}, sum {sum}");
}

/// The attention-side HC chain at layer 2, on his kernels, from layer 1's
/// residual to `attn_norm`.
#[test]
fn the_hc_chain_matches_the_reference_with_per_lane_weights() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_hc_chain_matches_the_reference_with_per_lane_weights: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_hc_chain_matches_the_reference_with_per_lane_weights: no device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, hc) = (shape.d_embd, shape.n_hc);
    let mix_hc = (2 * hc + hc * hc) as usize;
    let eps = v41_gpu::EXPECTED.rms_eps;
    let hc_values = (d * hc) as usize;

    let residual = layer1_residual();
    let pre = layer2_pre();

    // ds41_hc_mix at layer 2, off the residual rather than after_attn.
    let flat = bridge.rms_norm_plain(&residual, hc_values as u32, 1, eps).expect("flat norm");
    let (n, h) = want(2, "hc_flat_norm");
    assert_eq!(flat.len() as u32, n);
    assert_eq!(hash(&flat), h, "hc_flat_norm differs: ours {:016x}, his {h:016x}", hash(&flat));

    let (w, _) =
        v41_gpu::tensor_bytes(&g, bytes, "blk.2.hc_attn_fn.weight", GgmlType::F16).expect("fn");
    let mix = bridge.matmul_f16(w, hc_values as u32, mix_hc as u32, &flat).expect("mix");
    let (n, h) = want(2, "hc_mix");
    assert_eq!(mix.len() as u32, n);
    assert_eq!(hash(&mix), h, "hc_mix differs: ours {:016x}, his {h:016x}", hash(&mix));

    let split = bridge
        .hc_split_sinkhorn(
            &mix,
            &v41_gpu::read_f32_tensor(&g, bytes, "blk.2.hc_attn_scale.weight").expect("scale"),
            &v41_gpu::read_f32_tensor(&g, bytes, "blk.2.hc_attn_base.weight").expect("base"),
            hc,
            20,
            1e-6,
        )
        .expect("split");
    let (n, h) = want(2, "hc_attn_split");
    assert_eq!(split.len() as u32, n);
    assert_eq!(hash(&split), h, "hc_attn_split differs: ours {:016x}", hash(&split));

    // THE POINT OF THIS FILE: the weighted sum with four distinct gates over
    // four distinct lanes.
    let presum = bridge.hc_weighted_sum(&residual, &pre, d, hc).expect("his weighted sum");
    let (n, h) = want(2, "x_attn_presum");
    assert_eq!(presum.len() as u32, n);
    assert_eq!(
        hash(&presum),
        h,
        "x_attn_presum differs: ours {:016x}, his {h:016x}",
        hash(&presum)
    );

    // Permuting the gates must change the answer. At layer 0 it did not, because
    // the lanes were identical and only the sum mattered; here each of the
    // 4! - 1 = 23 other orders must give different bits.
    let mut moved = 0;
    for perm in [
        [1usize, 0, 2, 3],
        [0, 2, 1, 3],
        [0, 1, 3, 2],
        [3, 2, 1, 0],
        [1, 2, 3, 0],
    ] {
        let p: Vec<f32> = perm.iter().map(|&i| pre[i]).collect();
        let got = bridge.hc_weighted_sum(&residual, &p, d, hc).expect("weighted sum");
        if hash(&got) != hash(&presum) {
            moved += 1;
        }
    }
    assert_eq!(
        moved, 5,
        "{moved} of 5 gate permutations changed the result; a weighted sum that only used \
         sum(gates) would change on none of them, which is exactly what layer 0 could not rule \
         out"
    );
    // The scalar-sum form his layer-0 shape degenerates to must FAIL here.
    let flat_gates = vec![pre.iter().sum::<f32>() / hc as f32; hc as usize];
    assert_ne!(
        hash(&bridge.hc_weighted_sum(&residual, &flat_gates, d, hc).expect("sum")),
        hash(&presum),
        "spreading the gate sum evenly across the four lanes gives the same answer, so the \
         per-lane weighting is still untested"
    );

    let mut x = presum.clone();
    bridge.bf16_round(&mut x).expect("bf16");
    let (n, h) = want(2, "x_attn");
    assert_eq!(x.len() as u32, n);
    assert_eq!(hash(&x), h, "x_attn differs after the BF16 round: ours {:016x}", hash(&x));
    // Unlike layer 0, where the embedding table happened to hold bf16-exact
    // values and the round was a no-op, here it must actually do something.
    assert_ne!(
        hash(&x),
        hash(&presum),
        "the BF16 round left x unchanged at layer 2 as well, so this stage still does not test it"
    );

    let normed = bridge
        .rms_norm_weight_bf16(
            &x,
            &v41_gpu::read_f32_tensor(&g, bytes, "blk.2.attn_norm.weight").expect("attn_norm"),
            eps,
        )
        .expect("weighted norm");
    let (n, h) = want(2, "attn_norm");
    assert_eq!(normed.len() as u32, n);
    assert_eq!(hash(&normed), h, "attn_norm differs: ours {:016x}", hash(&normed));
    // And it must be the very value `v41_index` starts its own gates from, so
    // the two files cannot drift apart.
    assert_eq!(
        hash(&normed),
        hash(&floats(include_bytes!("v41_ref/index/pos0_layer2_attn_norm.f32"))),
        "the attn_norm this chain computes is not the one the compressed-KV gates are fed"
    );
    eprintln!(
        "layer 2 HC chain on his kernels: flat_norm {:016x}, split {:016x}, presum {:016x}, \
         x {:016x}, attn_norm {:016x} — with four distinct lanes and four distinct gates",
        hash(&flat),
        hash(&split),
        hash(&presum),
        hash(&x),
        hash(&normed)
    );
}
