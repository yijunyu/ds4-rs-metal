//! The first real compute from UD-IQ1_S: one layer's routed MoE, on the GPU,
//! with the file's own IQ1_S expert weights.
//!
//! Everything before this gated the kernels on synthetic blocks. This drives
//! layer 0 of DeepSeek-V4.1-Flash-1017-UD-IQ1_S through the same bridge call a
//! decode would use — per-layer quant, three expert spans across the shard set,
//! the real router — and checks the fused SwiGLU intermediates against a CPU
//! decode of the same rows.
//!
//! The oracle is sampled rather than whole. A full reference for one layer is
//! 637M multiply-adds over 212M dequantised weights; the kernel exposes `mid`
//! per routed slot, so decoding just the sampled rows answers the same question
//! for the cost of 20 blocks each. `out` cannot be sampled that way — it sums
//! all 2304 mid values — so it is checked for being finite and non-degenerate
//! instead, which is what it can honestly be checked for here.
#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::{dequant_iq1_s, ShardedGguf};
use ds4_metal::v41_bridge::{carry, ExpertSpan, KernelSource, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::{self, V41Shape, V41Source};
use std::path::PathBuf;

const QK_K: usize = 256;
const CLAMP: f32 = 10.0;
const EXPERT_WEIGHT_SCALE: f32 = 1.5;

fn shard_dir() -> PathBuf {
    std::env::var("DS4_V41_IQ1S_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/models/DeepSeek-V4.1-Flash-1017-UD-IQ1_S"))
    })
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[test]
fn layer_0s_iq1_s_experts_compute_on_the_gpu_and_match_a_cpu_decode() {
    let dir = shard_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no UD-IQ1_S shard set at {}", dir.display());
        return;
    }
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    let (gate_ty, up_ty, down_ty) = src.expert_types(0).expect("layer 0 expert types");
    assert_eq!(
        (gate_ty, up_ty, down_ty),
        (GgmlType::IQ1_S, GgmlType::IQ1_S, GgmlType::IQ1_S),
        "layer 0 is meant to be IQ1_S throughout in this export"
    );
    let quant = MoeExpertQuant { gate_up: gate_ty, down: down_ty };

    // A real activation of the right width. Its values come from the other
    // export, which is fine: both kernels and the oracle see the same input.
    let x = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    assert_eq!(x.len(), d as usize, "the checked-in activation is the wrong width");

    // The real router for this layer, so the six experts are the ones the model
    // would actually pick rather than an arbitrary six.
    let router = v41_gpu::read_f32_tensor_from(&src, "blk.0.ffn_gate_inp.weight")
        .expect("ffn_gate_inp");
    let mut rb = Vec::new();
    for v in &router {
        rb.extend_from_slice(&v.to_le_bytes());
    }
    let logits = bridge.matmul_f32(&rb, d, n_expert, &x).expect("router matvec");
    let bias = v41_gpu::read_f32_tensor_from(&src, "blk.0.exp_probs_b.bias").expect("bias");
    let sel = bridge.router_select(&logits, &bias, used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None).expect("router").0.resolve();
    assert_eq!(sel.selected.len(), used as usize, "the router picked {} experts", sel.selected.len());
    eprintln!("layer 0 routes to experts {:?}", sel.selected);

    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.0.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        ExpertSpan { bytes, offset }
    };
    let (gs, us, ds) = (span("ffn_gate_exps"), span("ffn_up_exps"), span("ffn_down_exps"));

    let moe = bridge
        .routed_moe_ids(quant, gs, us, ds, &sel.selected, 0, &x, &sel.weights, ff, d, n_expert, CLAMP, None)
        .expect("the routed MoE on real IQ1_S weights");

    // --- the oracle, on sampled mid rows.
    let row_bytes = (d as usize / QK_K) * 50;
    let expert_bytes = row_bytes * ff as usize;
    let decode_row = |sp: &ExpertSpan<'_>, expert: usize, row: usize| -> Vec<f32> {
        let at = sp.offset + expert * expert_bytes + row * row_bytes;
        dequant_iq1_s(&sp.bytes[at..at + row_bytes])
    };
    // Spread across the mid dimension, including both ends and a threadgroup
    // boundary (NR0=4 x NSG=2 means rows come in eights).
    const ROWS: &[usize] = &[0, 1, 7, 8, 9, 1000, 2302, 2303];
    let mut worst = 0f64;
    for (slot, &e) in sel.selected.iter().enumerate() {
        let rw = sel.weights[slot] as f64;
        for &row in ROWS {
            let (mut sg, mut su) = (0f64, 0f64);
            let wg = decode_row(&gs, e as usize, row);
            let wu = decode_row(&us, e as usize, row);
            assert_eq!(wg.len(), d as usize, "a decoded row is the wrong width");
            for i in 0..d as usize {
                sg += wg[i] as f64 * x[i] as f64;
                su += wu[i] as f64 * x[i] as f64;
            }
            let gclamped = sg.min(CLAMP as f64);
            let uclamped = su.clamp(-(CLAMP as f64), CLAMP as f64);
            let want = (gclamped / (1.0 + (-gclamped).exp())) * uclamped * rw;
            let got = moe.mid[slot * ff as usize + row] as f64;
            let scale = want.abs().max(1e-4);
            let err = (got - want).abs() / scale;
            assert!(
                err < 2e-3,
                "slot {slot} (expert {e}) row {row}: got {got}, want {want} ({err:.3e})"
            );
            worst = worst.max(err);
        }
    }
    eprintln!(
        "worst relative error over {} slots x {} sampled mid rows: {worst:.3e}",
        sel.selected.len(),
        ROWS.len()
    );

    // --- what `out` can honestly be checked for.
    assert_eq!(moe.out.len(), d as usize, "the down projection is the wrong width");
    assert!(moe.out.iter().all(|v| v.is_finite()), "the output has non-finite values");
    let nonzero = moe.out.iter().filter(|v| **v != 0.0).count();
    assert!(
        nonzero > d as usize * 9 / 10,
        "only {nonzero} of {d} outputs are non-zero, so the down projection did not run"
    );
    let max = moe.out.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mean = moe.out.iter().map(|v| v.abs() as f64).sum::<f64>() / d as f64;
    eprintln!("down projection: {nonzero}/{d} non-zero, max |v| {max:.4}, mean |v| {mean:.4}");
    assert!(max < 1e3, "the output is implausibly large ({max}), which is what a wrong stride looks like");

    // Anti-vacuity: a different routing must give a different answer, or the
    // comparison above would pass against a kernel ignoring `selected`.
    let mut rotated = sel.selected.clone();
    rotated.rotate_left(1);
    let other = bridge
        .routed_moe_ids(quant, gs, us, ds, &rotated, 0, &x, &sel.weights, ff, d, n_expert, CLAMP, None)
        .expect("permuted routing");
    let moved = other
        .out
        .iter()
        .zip(&moe.out)
        .fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()));
    eprintln!("rotating the expert ids moves the output by {moved:.4} (max |v| {max:.4})");
    assert!(moved > 1e-6, "permuting the routing changed nothing");
}

/// The source selector must not silently substitute. Asking for the reference's
/// IQ1_S kernel has to fail, because he has none — the first version of this
/// fix resolved it to ours quietly, which would let a comparison gate report a
/// comparison it never made.
#[test]
fn forcing_the_reference_on_an_iq1_s_kernel_is_an_error() {
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    // The reference HAS an IQ2_XXS six-expert sum -- it was our emitter that
    // lacked one, not his library. Only the IQ1_S arms are ours alone.
    assert!(
        bridge.antirez_has("kernel_mul_mv_id_iq2_xxs_sum6_f32"),
        "the reference's IQ2_XXS six-expert sum has gone; the comparison gate below \
         depends on it"
    );
    for name in
        ["kernel_mul_mv_id_iq1_s_pair_swiglu_f32", "kernel_mul_mv_id_iq1_s_sum6_f32"]
    {
        assert!(!bridge.antirez_has(name), "the reference unexpectedly has {name}");
        // Unforced: ours, with no fuss.
        assert_eq!(
            bridge.source_for_available(name).expect("unforced"),
            ds4_metal::v41_bridge::KernelSource::Ours,
            "{name} should resolve to ours when nothing is forced"
        );
        // Forced to his: an error that names the kernel.
        bridge.force_kernel_source(Some(ds4_metal::v41_bridge::KernelSource::Antirez));
        let e = bridge.source_for_available(name).expect_err("forcing his should fail");
        bridge.force_kernel_source(None);
        assert!(format!("{e}").contains(name), "the refusal does not name {name}: {e}");
    }
    // And a kernel he DOES have still honours the override, or the check above
    // would be passing because everything fails.
    let shared = "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32";
    assert!(bridge.antirez_has(shared), "the reference should have {shared}");
    bridge.force_kernel_source(Some(ds4_metal::v41_bridge::KernelSource::Antirez));
    let got = bridge.source_for_available(shared).expect("his own kernel");
    bridge.force_kernel_source(None);
    assert_eq!(got, ds4_metal::v41_bridge::KernelSource::Antirez);
}


/// Our IQ2_XXS six-expert sum against HIS, on real UD-IQ1_S weights.
///
/// Discovered while fixing the source selector: the reference's library defines
/// `kernel_mul_mv_id_iq2_xxs_sum6_f32`. Our emitter had no such arm -- that gap
/// was real and is what the earlier commit filled -- but his library does, so
/// the arm has a reference to be compared against rather than only a synthetic
/// oracle. Layers 20-39 of this export are exactly the case: IQ1_S gate/up with
/// an IQ2_XXS down.
///
/// The per-kernel override is what makes this possible: the pair stays on ours
/// (he has no IQ1_S arm) while the down projection swaps between the two.
#[test]
fn our_iq2_xxs_sum6_matches_his_on_real_weights() {
    let dir = shard_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no UD-IQ1_S shard set at {}", dir.display());
        return;
    }
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the shard dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    // Layer 20: the mixed recipe, which is why this layer and not layer 0.
    const L: usize = 20;
    let (gate_ty, up_ty, down_ty) = src.expert_types(L).expect("expert types");
    assert_eq!(
        (gate_ty, down_ty),
        (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
        "layer {L} is meant to be the mixed recipe in this export"
    );
    assert_eq!(gate_ty, up_ty);
    let quant = MoeExpertQuant { gate_up: gate_ty, down: down_ty };

    let x = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    let router = v41_gpu::read_f32_tensor_from(&src, &format!("blk.{L}.ffn_gate_inp.weight"))
        .expect("ffn_gate_inp");
    let mut rb = Vec::new();
    for v in &router {
        rb.extend_from_slice(&v.to_le_bytes());
    }
    let logits = bridge.matmul_f32(&rb, d, n_expert, &x).expect("router matvec");
    let bias = v41_gpu::read_f32_tensor_from(&src, &format!("blk.{L}.exp_probs_b.bias"))
        .expect("bias");
    let sel = bridge.router_select(&logits, &bias, used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None).expect("router").0.resolve();

    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.{L}.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        ExpertSpan { bytes, offset }
    };
    let (gs, us, ds) = (span("ffn_gate_exps"), span("ffn_up_exps"), span("ffn_down_exps"));

    let run = || {
        bridge
            .routed_moe_ids(
                quant, gs, us, ds, &sel.selected, 0, &x, &sel.weights, ff, d, n_expert, CLAMP, None
            )
            .expect("routed moe")
    };

    const SUM6: &str = "kernel_mul_mv_id_iq2_xxs_sum6_f32";
    bridge.force_one_kernel_source(SUM6, Some(KernelSource::Ours));
    let ours = run();
    bridge.force_one_kernel_source(SUM6, Some(KernelSource::Antirez));
    let his = run();
    bridge.force_one_kernel_source(SUM6, None);

    // The pair feeds both, so `mid` must be identical by construction -- if it
    // is not, the two runs did not see the same input and the comparison below
    // would be meaningless.
    let mid_delta = ours
        .mid
        .iter()
        .zip(&his.mid)
        .fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()));
    assert_eq!(mid_delta, 0.0, "the two runs saw different SwiGLU intermediates");

    let scale = his.out.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30) as f64;
    let worst = ours
        .out
        .iter()
        .zip(&his.out)
        .fold(0f64, |m, (a, b)| m.max((*a as f64 - *b as f64).abs()))
        / scale;
    eprintln!(
        "layer {L} down projection, ours vs his: worst relative {worst:.3e} (max |v| {scale:.4})"
    );
    assert!(worst < 1e-5, "our IQ2_XXS six-expert sum differs from his: {worst:.3e}");
    // Anti-vacuity: both must have computed something.
    assert!(
        his.out.iter().filter(|v| **v != 0.0).count() > d as usize * 9 / 10,
        "his down projection produced mostly zeros, so the agreement proves nothing"
    );
}
