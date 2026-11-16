//! V4.1's MoE half on the reference's kernels: the router and the shared expert.
//!
//! The attention half is settled (`v41_bridge_stages`, fourteen stages at layer
//! 0). This is the other half of `ds41_graph_layer`, taken in his order out of
//! `ds41_moe_partial`: the router matvec, `ds4_gpu_router_select_tensor`'s nine
//! dispatches, then the shared expert's gate/up/swiglu/down. The routed experts
//! are NOT here — those stream IQ2_XXS and Q2_K rows out of a 341 GB file
//! through `ds4_gpu_routed_moe_one_tensor` and are the next step, not this one.
//!
//! **Two layers, not one.** Layer 0 and layer 2 differ in more than weights: 2
//! is the first layer that publishes compressed KV, so it is the layer the rest
//! of the port needs anyway, and running the MoE at both means a step that
//! happens to be right for layer 0's inputs is caught.
//!
//! The input is the checked-in `moe/pos0_layer<L>_ffn_norm.f32`, the tap's own
//! `g->norm` at the moment `ds41_moe_partial` reads it. Its hash is checked
//! against the fixture row first, so a mismatch downstream cannot be the input.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::{carry, V41Bridge};
use ds4_metal::v41_gpu::{self, V41Shape};

const STAGES: &str = include_str!("v41_ref/france_meander_stages.tsv");

/// V4.1's `expert_weight_scale` and `swiglu_clamp_exp` from his shape table.
const EXPERT_WEIGHT_SCALE: f32 = 1.5;
const SWIGLU_CLAMP_EXP: f32 = 10.0;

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

fn hash_i32(v: &[i32]) -> u64 {
    v41_gpu::fnv1a64(&v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn ffn_norm_fixture(layer: u32) -> Vec<f32> {
    match layer {
        0 => floats(include_bytes!("v41_ref/moe/pos0_layer0_ffn_norm.f32")),
        2 => floats(include_bytes!("v41_ref/moe/pos0_layer2_ffn_norm.f32")),
        _ => panic!("no checked-in ffn_norm for layer {layer}"),
    }
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The checked-in input files must be the states the fixture's own rows record,
/// and the two layers must not be the same vector.
#[test]
fn the_checked_in_ffn_norms_are_the_fixture_rows() {
    for layer in [0u32, 2] {
        let x = ffn_norm_fixture(layer);
        let (n, h) = want(layer, "ffn_norm");
        assert_eq!(x.len() as u32, n, "layer {layer}: {} floats for a {n}-wide row", x.len());
        assert_eq!(
            hash(&x),
            h,
            "layer {layer}: the checked-in ffn_norm is not the fixture's row. Re-export it from \
             the tap run that produced france_meander_stages.tsv."
        );
    }
    assert_ne!(
        hash(&ffn_norm_fixture(0)),
        hash(&ffn_norm_fixture(2)),
        "the two layers' FFN norms are identical, so running both proves nothing"
    );
}

/// The patch that produced the MoE rows must still tap them, and every MoE
/// stage must be in the fixture. Without this, deleting a tap would quietly
/// turn the gates below into skips.
#[test]
fn the_tap_patch_still_taps_the_moe_stages() {
    const PATCH: &str = include_str!("v41_ref/v41_layer_tap.patch");
    for stage in [
        "moe_route_logits",
        "moe_route_probs",
        "moe_selected",
        "moe_route_weights",
        "moe_shared_gate",
        "moe_shared_up",
        "moe_shared_mid",
        "moe_shared",
        "moe_routed",
        "after_attn",
        "hc_ffn_flat_norm",
        "hc_ffn_mix",
        "hc_ffn_split",
    ] {
        assert!(PATCH.contains(&format!("\"{stage}\"")), "the patch no longer taps {stage}");
        for layer in [0u32, 2] {
            assert!(
                stage_row(0, layer, stage).is_some(),
                "the fixture has no {stage} row at layer {layer}"
            );
        }
    }
    // The widths the fixture records must be the model's, not some default.
    assert_eq!(want(0, "moe_route_logits").0, 384, "one logit an expert");
    assert_eq!(want(0, "moe_selected").0, 6, "six experts a token");
    assert_eq!(want(0, "moe_shared_gate").0, 2304, "n_ff_exp");
    assert_eq!(want(0, "moe_shared").0, 5120, "d_embd");
}

/// `ds41_matmul(g->route_logits, l->ffn_gate_inp, g->norm, round = false)` then
/// `ds4_gpu_router_select_tensor`, both on his kernels, at two layers.
#[test]
fn the_router_matches_the_reference_at_two_layers() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_router_matches_the_reference_at_two_layers: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_router_matches_the_reference_at_two_layers: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let n_expert = shape.n_expert;
    let used = shape.n_expert_used;

    for layer in [0u32, 2] {
        let norm = ffn_norm_fixture(layer);
        let (wgi, dims) =
            v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{layer}.ffn_gate_inp.weight"), GgmlType::F32)
                .expect("ffn_gate_inp");
        assert_eq!(
            dims,
            vec![d as u64, n_expert as u64],
            "layer {layer}: the router weight is not [d_embd, n_expert]"
        );
        let logits = bridge.matmul_f32(wgi, d, n_expert, &norm).expect("his router matvec");
        let (n, h) = want(layer, "moe_route_logits");
        assert_eq!(logits.len() as u32, n);
        assert_eq!(
            hash(&logits),
            h,
            "layer {layer}: route_logits differ: ours {:016x}, his {h:016x}. `ds41_matmul` passes \
             round = false here, so there is NO BF16 round on this stage — adding one is the \
             first suspect.",
            hash(&logits)
        );

        let bias = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.exp_probs_b.bias"))
            .expect("exp_probs_b.bias");
        assert_eq!(bias.len() as u32, n_expert);
        let sel =
            bridge.router_select(&logits, &bias, used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None).expect("his router").0.resolve();

        for (stage, got) in [
            ("moe_route_probs", hash(&sel.probs)),
            ("moe_route_weights", hash(&sel.weights)),
        ] {
            let (n, h) = want(layer, stage);
            let len = if stage == "moe_route_probs" { sel.probs.len() } else { sel.weights.len() };
            assert_eq!(len as u32, n);
            assert_eq!(
                got, h,
                "layer {layer}: {stage} differs: ours {got:016x}, his {h:016x}"
            );
        }
        let (n, h) = want(layer, "moe_selected");
        assert_eq!(sel.selected.len() as u32, n);
        assert_eq!(
            hash_i32(&sel.selected),
            h,
            "layer {layer}: the selected expert ids differ: ours {:016x} ({:?}), his {h:016x}",
            hash_i32(&sel.selected),
            sel.selected
        );

        // The selection semantics, settled independently of his kernels: the
        // ids must be the top `used` of probs PLUS bias, while the weights come
        // from probs WITHOUT it. If the bias were added in place, the ids would
        // still match and the weights would not.
        let mut order: Vec<usize> = (0..n_expert as usize).collect();
        order.sort_by(|&a, &b| {
            (sel.probs[b] + bias[b])
                .partial_cmp(&(sel.probs[a] + bias[a]))
                .unwrap()
                .then(a.cmp(&b))
        });
        let top: Vec<i32> = order[..used as usize].iter().map(|&i| i as i32).collect();
        assert_eq!(
            sel.selected, top,
            "layer {layer}: his argsort picked {:?} where the biased scores rank {top:?}",
            sel.selected
        );
        let gathered: Vec<f32> = sel.selected.iter().map(|&i| sel.probs[i as usize]).collect();
        let total: f32 = gathered.iter().sum();
        for (k, (w, p)) in sel.weights.iter().zip(&gathered).enumerate() {
            let expect = p / total * EXPERT_WEIGHT_SCALE;
            assert!(
                (w - expect).abs() <= 2e-6 * expect.abs().max(1.0),
                "layer {layer} weight {k}: {w} is not probs/sum*scale = {expect}, so the \
                 normalisation reads the biased scores rather than the probs"
            );
        }
        let wsum: f32 = sel.weights.iter().sum();
        assert!(
            (wsum - EXPERT_WEIGHT_SCALE).abs() < 1e-4,
            "layer {layer}: the six weights sum to {wsum}, not the {EXPERT_WEIGHT_SCALE} the \
             normalise-then-scale leaves"
        );
        assert!(
            sel.selected.iter().all(|&i| i >= 0 && (i as u32) < n_expert),
            "layer {layer}: an expert id is out of range: {:?}",
            sel.selected
        );
        let mut distinct = sel.selected.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(
            distinct.len(),
            used as usize,
            "layer {layer}: the argsort returned a repeated expert: {:?}",
            sel.selected
        );

        // The probs are `sqrt(softplus(logits))`, checked against the formula
        // rather than against his kernel restating itself.
        for (i, (p, l)) in sel.probs.iter().zip(&logits).enumerate().take(64) {
            let cpu = (l.max(-80.0).exp().ln_1p()).sqrt();
            assert!(
                (p - cpu).abs() <= 1e-5 * cpu.max(1.0),
                "layer {layer} prob {i}: {p} is not sqrt(softplus({l})) = {cpu}"
            );
        }

        // Anti-vacuity on the scale: a different one must move the weights.
        let other =
            bridge.router_select(&logits, &bias, used, 2.5, None, carry::Buffers::None).expect("router at another scale").0.resolve();
        assert_ne!(
            hash(&other.weights),
            hash(&sel.weights),
            "layer {layer}: the expert weight scale does nothing, so matching his weights here \
             does not pin 1.5"
        );
        assert_eq!(
            hash_i32(&other.selected),
            hash_i32(&sel.selected),
            "layer {layer}: the scale changed the SELECTION, which it must not"
        );
        // MEASURED, not assumed: `exp_probs_b.bias` is about 9.84 at layer 0
        // and 10.78 at layer 2, with a spread of roughly 0.14 across the 384
        // experts — a near-constant offset. So zeroing it does NOT change the
        // chosen six at either layer, and "the selection matches with the real
        // bias" is therefore no evidence that the bias buffer is read at all.
        // A bias that must change the answer is what tests that.
        let unbiased = bridge
            .router_select(&logits, &vec![0.0f32; n_expert as usize], used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None)
            .expect("router without the bias").0.resolve();
        assert_eq!(
            hash(&unbiased.probs),
            hash(&sel.probs),
            "layer {layer}: zeroing the bias changed the PROBS, so the bias is being added in \
             place rather than into its own score buffer"
        );
        let spread = bias.iter().fold(f32::MIN, |m, v| m.max(*v))
            - bias.iter().fold(f32::MAX, |m, v| m.min(*v));
        let forced = {
            // Push one expert that was NOT chosen to the top.
            let outsider = (0..n_expert as i32)
                .find(|i| !sel.selected.contains(i))
                .expect("an unselected expert");
            let mut b = bias.clone();
            b[outsider as usize] += 1.0e3;
            let r = bridge
                .router_select(&logits, &b, used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None)
                .expect("router with a forced bias").0.resolve();
            assert_eq!(
                r.selected[0], outsider,
                "layer {layer}: a bias of +1000 on expert {outsider} did not put it first, so \
                 the bias buffer is not reaching the selection"
            );
            assert_eq!(
                hash(&r.probs),
                hash(&sel.probs),
                "layer {layer}: the forced bias changed the probs too"
            );
            r
        };
        assert_ne!(
            hash_i32(&forced.selected),
            hash_i32(&sel.selected),
            "layer {layer}: forcing one expert left the selection identical"
        );
        eprintln!(
            "layer {layer}: bias mean {:.4}, spread {spread:.4}; zeroing it {} the chosen six",
            bias.iter().sum::<f32>() / bias.len() as f32,
            if unbiased.selected == sel.selected { "does not change" } else { "changes" }
        );
        eprintln!(
            "layer {layer} router: logits {:016x}, probs {:016x}, selected {:?}, weights {:?}",
            hash(&logits),
            hash(&sel.probs),
            sel.selected,
            sel.weights
        );
    }
}

/// The shared expert: `ffn_gate_shexp` and `ffn_up_shexp` matvecs, his SwiGLU
/// with `DS4_SWIGLU_CLAMP_EXP`, the BF16 round, then `ffn_down_shexp`.
///
/// Every V4.1 token runs this, routed experts or not, so it is the half of the
/// MoE that does not depend on expert streaming.
#[test]
fn the_shared_expert_matches_the_reference_at_two_layers() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_shared_expert_matches_the_reference_at_two_layers: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_shared_expert_matches_the_reference_at_two_layers: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let ff = shape.n_ff_exp;

    for layer in [0u32, 2] {
        let norm = ffn_norm_fixture(layer);
        let q8 = |name: &str| {
            v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{layer}.{name}.weight"), GgmlType::Q8_0)
                .unwrap_or_else(|e| panic!("{name} at layer {layer}: {e}"))
                .0
        };
        let (wg, wu, wd) = (q8("ffn_gate_shexp"), q8("ffn_up_shexp"), q8("ffn_down_shexp"));

        // Both projections round to BF16: `ds41_matmul(..., round = true)`.
        let gate = bridge.matmul_q8_0_bf16(wg, d, ff, &norm).expect("gate");
        let up = bridge.matmul_q8_0_bf16(wu, d, ff, &norm).expect("up");
        for (stage, v) in [("moe_shared_gate", &gate), ("moe_shared_up", &up)] {
            let (n, h) = want(layer, stage);
            assert_eq!(v.len() as u32, n);
            assert_eq!(
                hash(v),
                h,
                "layer {layer}: {stage} differs: ours {:016x}, his {h:016x}",
                hash(v)
            );
        }
        assert_ne!(hash(&gate), hash(&up), "layer {layer}: gate and up are the same vector");

        // `ds4_gpu_swiglu_tensor(mid, gate, up, n_ff_exp, clamp, 1.0)` then
        // `ds41_bf16`. The weight argument is 1.0 here, not the expert weight.
        let mut mid = bridge.swiglu(&gate, &up, SWIGLU_CLAMP_EXP, 1.0, false).expect("his swiglu");
        bridge.bf16_round(&mut mid).expect("bf16");
        let (n, h) = want(layer, "moe_shared_mid");
        assert_eq!(mid.len() as u32, n);
        assert_eq!(
            hash(&mid),
            h,
            "layer {layer}: moe_shared_mid differs: ours {:016x}, his {h:016x}. The suspects are \
             the clamp ({SWIGLU_CLAMP_EXP}), the 1.0 weight, and whether the BF16 round comes \
             after the SwiGLU rather than before it.",
            hash(&mid)
        );

        let shared = bridge.matmul_q8_0_bf16(wd, ff, d, &mid).expect("down");
        let (n, h) = want(layer, "moe_shared");
        assert_eq!(shared.len() as u32, n);
        assert_eq!(
            hash(&shared),
            h,
            "layer {layer}: moe_shared differs: ours {:016x}, his {h:016x}",
            hash(&shared)
        );

        // The clamp has to matter, or matching `mid` would not pin 10.0. It
        // bounds the exponent inside the SiLU, so a tight clamp changes the
        // large-magnitude gates and nothing else.
        let tight = bridge.swiglu(&gate, &up, 0.25, 1.0, false).expect("swiglu");
        assert_ne!(
            hash(&tight),
            hash(&bridge.swiglu(&gate, &up, SWIGLU_CLAMP_EXP, 1.0, false).expect("swiglu")),
            "layer {layer}: the SwiGLU clamp does nothing on this input, so 10.0 is untested here"
        );
        // And the BF16 round after the SwiGLU is not a no-op, unlike the one on
        // `x` at layer 0 (where the embedding table happened to be bf16-exact).
        let raw = bridge.swiglu(&gate, &up, SWIGLU_CLAMP_EXP, 1.0, false).expect("swiglu");
        assert_ne!(
            hash(&raw),
            hash(&mid),
            "layer {layer}: the BF16 round left the SwiGLU output unchanged, so this stage does \
             not test it"
        );
        eprintln!(
            "layer {layer} shared expert: gate {:016x}, up {:016x}, mid {:016x}, out {:016x}",
            hash(&gate),
            hash(&up),
            hash(&mid),
            hash(&shared)
        );
    }
}

/// The routed experts' byte strides, settled against the FILE's own layout
/// rather than against his host.
///
/// `ds41_moe_partial` derives them as `tensor_nbytes(type, DS4_N_EMBD)` for a
/// gate/up row and `tensor_nbytes(type, DS4_N_FF_EXP)` for a down row, then
/// multiplies by the other dimension for the per-expert stride. Everything the
/// routed MoE does rests on those four numbers: a wrong expert stride reads
/// another expert's weights, which is a plausible-looking answer rather than a
/// crash. The gap between consecutive tensor offsets in the file is an
/// independent witness, so this needs neither his code nor his kernels.
#[test]
fn the_routed_expert_strides_match_the_file_layout() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_routed_expert_strides_match_the_file_layout: no V4.1 GGUF.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let (d, ff, n_expert) = (shape.d_embd as u64, shape.n_ff_exp as u64, shape.n_expert as u64);

    let mut sorted: Vec<_> = g.tensors.iter().collect();
    sorted.sort_by_key(|t| t.offset);

    // (name, the row's element count, the expected type, expected row bytes)
    for (name, row_elems, ty, row_bytes) in [
        ("ffn_gate_exps", d, GgmlType::IQ2_XXS, 1320u64),
        ("ffn_up_exps", d, GgmlType::IQ2_XXS, 1320),
        ("ffn_down_exps", ff, GgmlType::Q2_K, 756),
    ] {
        let full = format!("blk.0.{name}.weight");
        let i = sorted
            .iter()
            .position(|t| t.name == full)
            .unwrap_or_else(|| panic!("the file has no {full}"));
        let t = sorted[i];
        assert_eq!(t.ttype, ty, "{full} is {:?}", t.ttype);
        // One row of `row_elems`, from the type's own block layout.
        let bs = ty.block_size() as u64;
        assert_eq!(row_elems % bs, 0, "{full}: a row of {row_elems} is not whole blocks of {bs}");
        let computed_row = row_elems / bs * ty.type_size() as u64;
        assert_eq!(
            computed_row, row_bytes,
            "{full}: a row is {computed_row} bytes, not the {row_bytes} his host computes"
        );
        // The other dimension gives the per-expert stride, and 384 of those
        // must be exactly the distance to the next tensor in the file.
        let n: u64 = t.dims.iter().product();
        let total = n / bs * ty.type_size() as u64;
        assert_eq!(
            total % n_expert,
            0,
            "{full}: {total} bytes do not divide into {n_expert} experts"
        );
        let per_expert = total / n_expert;
        let other_dim = t.dims[1];
        assert_eq!(
            per_expert,
            computed_row * other_dim,
            "{full}: the per-expert stride is not one row times {other_dim}"
        );
        let gap = sorted
            .get(i + 1)
            .map(|next| next.offset - t.offset)
            .expect("a tensor after the experts");
        assert_eq!(
            gap, total,
            "{full}: the file leaves {gap} bytes before the next tensor but the layout wants \
             {total}; one of the two is wrong and the strides below would read the wrong expert"
        );
        eprintln!("{full}: row {computed_row} B, expert {per_expert} B, tensor {total} B");
    }
    // His engine prints 9.49 MiB an expert; this is where that comes from.
    let per_token = 2 * 1320 * ff + 756 * d;
    eprintln!(
        "one routed expert is {per_token} B ({:.2} MiB); six of them is {:.2} MiB a token",
        per_token as f64 / (1024.0 * 1024.0),
        6.0 * per_token as f64 / (1024.0 * 1024.0)
    );
    assert_eq!(per_token, 9_953_280, "an expert is not the 9.49 MiB his loader reports");
}

/// `ds4_gpu_routed_moe_one_tensor`: the six routed experts, on his slots6
/// kernels, at layers 0 and 2.
///
/// This closes the MoE half. The fixture's `moe_routed` row is what his engine
/// left in `g->routed`, and `moe_block` is that plus the shared expert with a
/// BF16 round, which is the whole of `ds41_moe_finish` at `tp_world == 1`.
///
/// **Why the slots6 kernels and not the `_id_` pair.** His `_id_` variants bind
/// one buffer covering all 384 experts and index it with `ids` inside the
/// kernel. That is the resident path, and V4.1 cannot be resident on this box:
/// the Q2 file is about 341 GB. With streaming on, the host resolves the route
/// on the CPU and binds one buffer per selected expert, and the slots6 kernel
/// has no `ids` argument at all. The address-table variants take over once the
/// cache is warm — `ds4_gpu_stream_expert_split_ready` is four decode tokens
/// and a half-full cache, with no env var involved — so the two-position
/// reference run that produced this fixture is in the slots6 regime, and a
/// longer run would NOT be. That is a property of the fixture, not of the port.
#[test]
fn the_routed_experts_match_the_reference_at_two_layers() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_routed_experts_match_the_reference_at_two_layers: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_routed_experts_match_the_reference_at_two_layers: no bridge/device.");
        return;
    };
    use ds4_metal::v41_bridge::RoutedExpert;

    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);
    let gate_expert_bytes = (d as usize / 256) * 66 * ff as usize;
    let down_expert_bytes = (ff as usize / 256) * 84 * d as usize;

    for layer in [0u32, 2] {
        let norm = ffn_norm_fixture(layer);

        // Re-derive the route, so this test does not depend on a hand-copied
        // expert list: it is the same chain the router gate above proves.
        let (wgi, _) = v41_gpu::tensor_bytes(
            &g,
            bytes,
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            GgmlType::F32,
        )
        .expect("ffn_gate_inp");
        let logits = bridge.matmul_f32(wgi, d, n_expert, &norm).expect("router matvec");
        let bias = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.exp_probs_b.bias"))
            .expect("bias");
        let sel =
            bridge.router_select(&logits, &bias, used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None).expect("router").0.resolve();
        assert_eq!(
            hash_i32(&sel.selected),
            want(layer, "moe_selected").1,
            "layer {layer}: the route this test feeds the experts is not his"
        );

        // Slice the six selected experts out of the three expert tensors.
        let whole = |name: &str, ty| {
            v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{layer}.{name}.weight"), ty)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .0
        };
        let (ge, ue, de) = (
            whole("ffn_gate_exps", GgmlType::IQ2_XXS),
            whole("ffn_up_exps", GgmlType::IQ2_XXS),
            whole("ffn_down_exps", GgmlType::Q2_K),
        );
        fn slice(t: &[u8], stride: usize, e: i32) -> &[u8] {
            let o = e as usize * stride;
            &t[o..o + stride]
        }
        let experts: Vec<RoutedExpert> = sel
            .selected
            .iter()
            .map(|&e| RoutedExpert {
                gate: slice(ge, gate_expert_bytes, e),
                up: slice(ue, gate_expert_bytes, e),
                down: slice(de, down_expert_bytes, e),
            })
            .collect();

        let r = bridge
            .routed_moe_slots6(&experts, &norm, &sel.weights, ff, d, n_expert, SWIGLU_CLAMP_EXP)
            .expect("his routed MoE");
        assert_eq!(r.out.len() as u32, d);
        assert_eq!(r.mid.len(), used as usize * ff as usize);

        let (n, h) = want(layer, "moe_routed");
        assert_eq!(r.out.len() as u32, n);
        assert_eq!(
            hash(&r.out),
            h,
            "layer {layer}: moe_routed differs: ours {:016x}, his {h:016x}. The suspects, in \
             order: the per-expert byte stride, the order of the six slots (his host binds them \
             in `selected` order, so slot i is expert selected[i], NOT expert i), the route \
             weight the pair kernel folds into mid, and the clamp.",
            hash(&r.out)
        );

        // `ds41_moe_finish` at tp_world == 1: add the shared expert, round.
        let q8 = |name: &str| {
            v41_gpu::tensor_bytes(&g, bytes, &format!("blk.{layer}.{name}.weight"), GgmlType::Q8_0)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .0
        };
        let gate = bridge.matmul_q8_0_bf16(q8("ffn_gate_shexp"), d, ff, &norm).expect("gate");
        let up = bridge.matmul_q8_0_bf16(q8("ffn_up_shexp"), d, ff, &norm).expect("up");
        let mut mid = bridge.swiglu(&gate, &up, SWIGLU_CLAMP_EXP, 1.0, false).expect("swiglu");
        bridge.bf16_round(&mut mid).expect("bf16");
        let shared = bridge.matmul_q8_0_bf16(q8("ffn_down_shexp"), ff, d, &mid).expect("down");
        let mut block: Vec<f32> =
            r.out.iter().zip(&shared).map(|(a, b)| a + b).collect();
        bridge.bf16_round(&mut block).expect("bf16");
        let (n, h) = want(layer, "moe_block");
        assert_eq!(block.len() as u32, n);
        assert_eq!(
            hash(&block),
            h,
            "layer {layer}: moe_block differs: ours {:016x}, his {h:016x}. routed and shared \
             both matched, so the suspect is ds41_moe_finish itself — the add, or the BF16 \
             round after it.",
            hash(&block)
        );

        // The route weight is folded into `mid` by the pair kernel, not applied
        // to the down output. Checked against the formula, and it makes the
        // weights load-bearing: a port that dropped them would match gate and
        // up and fail here.
        for slot in 0..used as usize {
            let base = slot * ff as usize;
            for k in [0usize, 1, ff as usize / 2, ff as usize - 1] {
                let (gv, uv) = (r.gate[base + k], r.up[base + k]);
                let gc = gv.min(SWIGLU_CLAMP_EXP);
                let uc = uv.clamp(-SWIGLU_CLAMP_EXP, SWIGLU_CLAMP_EXP);
                let expect = (gc / (1.0 + (-gc).exp())) * uc * sel.weights[slot];
                let got = r.mid[base + k];
                assert!(
                    (got - expect).abs() <= 1e-5 * expect.abs().max(1.0),
                    "layer {layer} slot {slot} element {k}: mid is {got}, not \
                     silu(min(gate,{SWIGLU_CLAMP_EXP})) * clamp(up) * weight = {expect}"
                );
            }
        }
        // MEASURED, and it bounds what this gate can claim: nothing in gate
        // or up reaches the 10.0 clamp at either layer (the largest magnitude
        // is printed below), so `min`/`clamp` are identities here. This input
        // therefore cannot distinguish `write_clamped = 0` from 1, and the
        // 10.0 is not load-bearing on it. What IS tested is that the clamp
        // argument reaches the kernel at all: a tight clamp must move `mid`.
        let over = r
            .gate
            .iter()
            .chain(&r.up)
            .filter(|v| v.abs() > SWIGLU_CLAMP_EXP)
            .count();
        let amax = r.gate.iter().chain(&r.up).fold(0.0f32, |m, v| m.max(v.abs()));
        let tight = bridge
            .routed_moe_slots6(&experts, &norm, &sel.weights, ff, d, n_expert, 0.25)
            .expect("routed MoE at a tight clamp");
        assert_ne!(
            hash(&tight.mid),
            hash(&r.mid),
            "layer {layer}: a clamp of 0.25 left mid unchanged, so the clamp argument does not \
             reach the kernel"
        );
        assert_eq!(
            hash(&tight.gate),
            hash(&r.gate),
            "layer {layer}: the clamp changed the GATE buffer, so write_clamped is not 0"
        );
        // And the six slots must differ from each other, or binding them in the
        // wrong order would go unnoticed.
        let slot_hash = |s: usize| hash(&r.mid[s * ff as usize..(s + 1) * ff as usize]);
        for a in 0..used as usize {
            for b in (a + 1)..used as usize {
                assert_ne!(
                    slot_hash(a),
                    slot_hash(b),
                    "layer {layer}: slots {a} and {b} of mid are identical, so slot ordering is \
                     untested here"
                );
            }
        }
        eprintln!(
            "layer {layer} routed MoE: out {:016x}, block {:016x}; largest |gate|/|up| is \
             {amax} and {over} of {} values exceed the {SWIGLU_CLAMP_EXP} clamp",
            hash(&r.out),
            hash(&block),
            2 * r.gate.len()
        );
    }
}

/// A whole V4.1 layer, end to end on his kernels: `embed` in, `residual` out.
///
/// The two places the HC lanes are written back both call
/// `ds4_gpu_hc_expand_split_tensor`: `ds41_graph_after_attention` with
/// `(block, residual, attn_split)` to make `after_attn`, and
/// `ds41_graph_after_moe` with `(moe_block, after_attn, ffn_split)` to make the
/// residual the next layer reads. Between them sits the FFN-side HC mix and
/// `ds4_gpu_hc_weighted_sum_split_tensor`, which is the same kernel as the
/// attention side's weighted sum reading a 24-wide split row instead of a bare
/// gate vector.
///
/// `ffn_split` has NO tap of its own. It is computed here and checked
/// indirectly, and the check is real rather than nominal: `x`, `ffn_norm` and
/// `residual` all depend on it and all three are compared against the
/// reference, so a wrong `ffn_split` fails at `x`.
#[test]
fn layer_0_closes_end_to_end_on_his_kernels() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP layer_0_closes_end_to_end_on_his_kernels: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP layer_0_closes_end_to_end_on_his_kernels: no bridge/device.");
        return;
    };
    use ds4_metal::v41_bridge::RoutedExpert;

    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, ff, hc) = (shape.d_embd, shape.n_ff_exp, shape.n_hc);
    let (n_expert, used) = (shape.n_expert, shape.n_expert_used);
    let mix_hc = (2 * hc + hc * hc) as usize;
    let eps = v41_gpu::EXPECTED.rms_eps;
    let hc_values = (d * hc) as usize;

    let f16 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, name, GgmlType::F16).unwrap_or_else(|e| panic!("{e}")).0
    };
    let q8 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, name, GgmlType::Q8_0).unwrap_or_else(|e| panic!("{e}")).0
    };
    let f32t = |name: &str| v41_gpu::read_f32_tensor(&g, bytes, name).expect("f32 tensor");

    // The residual entering layer 0 is the embedding; `block` is the attention
    // half's output, checked in because the tap writes its floats only under
    // DS4_V41_TAP_FULL. Both are pinned against the fixture's own rows, so a
    // stale copy of either cannot be mistaken for a wrong kernel below.
    let token: u32 = include_str!("v41_ref/france_meander_tokens.txt")
        .lines()
        .next()
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let residual = v41_gpu::embed_token_hc(&g, bytes, token, &shape).expect("embed");
    assert_eq!(residual.len(), hc_values);
    assert_eq!(hash(&residual), want(0, "embed").1, "the embedding is not his");
    let block = floats(include_bytes!("v41_ref/moe/pos0_layer0_block.f32"));
    assert_eq!(block.len() as u32, want(0, "block").0);
    assert_eq!(
        hash(&block),
        want(0, "block").1,
        "the checked-in block is not the fixture's row; re-export it from the tap run that \
         produced france_meander_stages.tsv"
    );

    // ds41_hc_mix on the ATTENTION side, for attn_split.
    let flat = bridge.rms_norm_plain(&residual, hc_values as u32, 1, eps).expect("flat norm");
    let mix = bridge
        .matmul_f16(f16("blk.0.hc_attn_fn.weight"), hc_values as u32, mix_hc as u32, &flat)
        .expect("mix");
    let attn_split = bridge
        .hc_split_sinkhorn(
            &mix,
            &f32t("blk.0.hc_attn_scale.weight"),
            &f32t("blk.0.hc_attn_base.weight"),
            hc,
            20,
            1e-6,
        )
        .expect("split");
    assert_eq!(hash(&attn_split), want(0, "hc_attn_split").1, "the attention split is not his");

    // ds41_graph_after_attention, step 1: after_attn = expand(block, residual,
    // attn_split), then the BF16 round over all 20480.
    let mut after_attn = bridge
        .hc_expand_split(&block, &residual, &attn_split, d, hc, false)
        .expect("his HC expand");
    assert_eq!(after_attn.len(), hc_values);
    bridge.bf16_round(&mut after_attn).expect("bf16");
    let (na, ha) = want(0, "after_attn");
    assert_eq!(after_attn.len() as u32, na);
    assert_eq!(
        hash(&after_attn),
        ha,
        "after_attn differs: ours {:016x}, his {ha:016x}",
        hash(&after_attn)
    );

    // Step 2: the FFN-side mix, off after_attn rather than the residual.
    let ffn_flat =
        bridge.rms_norm_plain(&after_attn, hc_values as u32, 1, eps).expect("ffn flat norm");
    let ffn_mix = bridge
        .matmul_f16(f16("blk.0.hc_ffn_fn.weight"), hc_values as u32, mix_hc as u32, &ffn_flat)
        .expect("ffn mix");
    let ffn_split = bridge
        .hc_split_sinkhorn(
            &ffn_mix,
            &f32t("blk.0.hc_ffn_scale.weight"),
            &f32t("blk.0.hc_ffn_base.weight"),
            hc,
            20,
            1e-6,
        )
        .expect("ffn split");
    for (stage, got) in [
        ("hc_ffn_flat_norm", hash(&ffn_flat)),
        ("hc_ffn_mix", hash(&ffn_mix)),
        ("hc_ffn_split", hash(&ffn_split)),
    ] {
        let (_, h) = want(0, stage);
        assert_eq!(got, h, "{stage} differs: ours {got:016x}, his {h:016x}");
    }
    assert_ne!(
        hash(&ffn_split),
        hash(&attn_split),
        "the FFN split equals the attention split, so this layer cannot tell the two mixes apart"
    );

    // Step 3: x = weighted_sum_split(after_attn, **attn_split**), then BF16.
    //
    // ATTN_SPLIT, not the ffn_split the mix above just produced. The FFN-side
    // mix runs here and its split is consumed later, by the expand after the
    // MoE; the sum feeding the FFN norm reads the ATTENTION split's gates. It
    // reads naturally the other way round and that is what this port did
    // first: everything upstream matched and `x` did not, which is what the
    // after_attn and hc_ffn_* taps were added to localise.
    let mut x = bridge
        .hc_weighted_sum_split(&after_attn, &attn_split, d, hc)
        .expect("his split weighted sum");
    bridge.bf16_round(&mut x).expect("bf16");
    let (nx, hx) = want(0, "x");
    assert_eq!(x.len() as u32, nx);
    assert_eq!(
        hash(&x),
        hx,
        "x differs: ours {:016x}, his {hx:016x}. The first suspect is WHICH split this reads: \
         ds41_graph_after_attention passes g->attn_split, not the g->ffn_split the mix on the \
         line above writes.",
        hash(&x)
    );
    // Pin that, since it is the one thing here a reader would get backwards.
    assert_ne!(
        hash(&x),
        {
            let mut w = bridge
                .hc_weighted_sum_split(&after_attn, &ffn_split, d, hc)
                .expect("sum");
            bridge.bf16_round(&mut w).expect("bf16");
            hash(&w)
        },
        "the FFN split gives the same x as the attention split, so this gate does not pin \
         which one his graph reads"
    );

    // Step 4: ffn_norm. Compared against BOTH the fixture row and the
    // separately checked-in dump the MoE gates use as their input, so the two
    // cannot drift apart.
    let ffn_norm =
        bridge.rms_norm_weight_bf16(&x, &f32t("blk.0.ffn_norm.weight"), eps).expect("ffn norm");
    let (nn, hn) = want(0, "ffn_norm");
    assert_eq!(ffn_norm.len() as u32, nn);
    assert_eq!(hash(&ffn_norm), hn, "ffn_norm differs: ours {:016x}", hash(&ffn_norm));
    assert_eq!(
        hash(&ffn_norm),
        hash(&ffn_norm_fixture(0)),
        "the ffn_norm this chain computes is not the one the MoE gates are fed"
    );

    // The MoE half, on the chain the gates above prove.
    let logits = bridge
        .matmul_f32(
            v41_gpu::tensor_bytes(&g, bytes, "blk.0.ffn_gate_inp.weight", GgmlType::F32)
                .expect("ffn_gate_inp")
                .0,
            d,
            n_expert,
            &ffn_norm,
        )
        .expect("router matvec");
    let sel = bridge
        .router_select(
            &logits,
            &f32t("blk.0.exp_probs_b.bias"),
            used,
            EXPERT_WEIGHT_SCALE,
            None,
            carry::Buffers::None,
        )
        .expect("router")
        .0
        .resolve();
    let gate = bridge
        .matmul_q8_0_bf16(q8("blk.0.ffn_gate_shexp.weight"), d, ff, &ffn_norm)
        .expect("gate");
    let up =
        bridge.matmul_q8_0_bf16(q8("blk.0.ffn_up_shexp.weight"), d, ff, &ffn_norm).expect("up");
    let mut shmid = bridge.swiglu(&gate, &up, SWIGLU_CLAMP_EXP, 1.0, false).expect("swiglu");
    bridge.bf16_round(&mut shmid).expect("bf16");
    let shared = bridge
        .matmul_q8_0_bf16(q8("blk.0.ffn_down_shexp.weight"), ff, d, &shmid)
        .expect("down");

    let gate_expert_bytes = (d as usize / 256) * 66 * ff as usize;
    let down_expert_bytes = (ff as usize / 256) * 84 * d as usize;
    let whole = |name: &str, ty| {
        v41_gpu::tensor_bytes(&g, bytes, name, ty).unwrap_or_else(|e| panic!("{name}: {e}")).0
    };
    let (ge, ue, de) = (
        whole("blk.0.ffn_gate_exps.weight", GgmlType::IQ2_XXS),
        whole("blk.0.ffn_up_exps.weight", GgmlType::IQ2_XXS),
        whole("blk.0.ffn_down_exps.weight", GgmlType::Q2_K),
    );
    fn at(t: &[u8], stride: usize, e: i32) -> &[u8] {
        let o = e as usize * stride;
        &t[o..o + stride]
    }
    let experts: Vec<RoutedExpert> = sel
        .selected
        .iter()
        .map(|&e| RoutedExpert {
            gate: at(ge, gate_expert_bytes, e),
            up: at(ue, gate_expert_bytes, e),
            down: at(de, down_expert_bytes, e),
        })
        .collect();
    let r = bridge
        .routed_moe_slots6(&experts, &ffn_norm, &sel.weights, ff, d, n_expert, SWIGLU_CLAMP_EXP)
        .expect("routed MoE");
    let mut moe_block: Vec<f32> = r.out.iter().zip(&shared).map(|(a, b)| a + b).collect();
    bridge.bf16_round(&mut moe_block).expect("bf16");
    assert_eq!(hash(&moe_block), want(0, "moe_block").1, "moe_block is not his");

    // ds41_graph_after_moe: the second expand, over after_attn this time, then
    // the BF16 round. Its output is what layer 1 reads.
    let mut next = bridge
        .hc_expand_split(&moe_block, &after_attn, &ffn_split, d, hc, false)
        .expect("his HC expand");
    bridge.bf16_round(&mut next).expect("bf16");
    let (nr, hr) = want(0, "residual");
    assert_eq!(next.len() as u32, nr);
    assert_eq!(
        hash(&next),
        hr,
        "residual differs: ours {:016x}, his {hr:016x}. Everything upstream matched, so the \
         suspect is this second expand — its residual operand is after_attn, NOT the layer's \
         input residual, and its split is ffn_split, not attn_split.",
        hash(&next)
    );

    // The two expands must not be the same call with the same answer, or one of
    // them is untested.
    assert_ne!(
        hash(&after_attn),
        hash(&next),
        "after_attn and the next residual are identical, so the second expand proves nothing"
    );
    // And the second expand must really read after_attn: feeding it the layer's
    // input residual instead must change the answer. That is the mistake the
    // error message above names first.
    let wrong = bridge
        .hc_expand_split(&moe_block, &residual, &ffn_split, d, hc, false)
        .expect("expand");
    assert_ne!(
        hash(&wrong),
        hash(&next),
        "expanding over the layer's input residual rather than after_attn gives the same bits, \
         so this gate does not pin which one his graph uses"
    );
    // Likewise the split: attn_split in place of ffn_split must fail.
    let wrong_split = bridge
        .hc_expand_split(&moe_block, &after_attn, &attn_split, d, hc, false)
        .expect("expand");
    assert_ne!(
        hash(&wrong_split),
        hash(&next),
        "the attention split gives the same residual as the FFN split"
    );

    eprintln!(
        "layer 0 end to end on his kernels: after_attn {:016x}, x {:016x}, ffn_norm {:016x}, \
         moe_block {:016x}, residual {:016x}",
        hash(&after_attn),
        hash(&x),
        hash(&ffn_norm),
        hash(&moe_block),
        hash(&next)
    );
}

/// The batch form of the six-slot routed MoE must agree with the single-token
/// form token for token.
///
/// The single-token call is the oracle here, and it is already pinned to his
/// engine by `the_routed_experts_match_the_reference_at_two_layers` above, so
/// this test does not need a fixture row of its own: it inherits that one.
///
/// **Why this earns its keep.** The two slots6 kernels carry the token index on
/// different grid axes -- the pair kernel on `z` (`iid1 = tgpig.z / nei0`) and
/// sum6 on `y` (`token = tgpig.y`). Launching both with the same widened axis,
/// or widening neither, does not fault: it silently leaves tokens 1..n reading
/// and writing token 0's slots, and every token comes back equal to the first.
/// Feeding genuinely different tokens in and requiring the per-token slices to
/// differ from each other as well as to match their serial counterparts is what
/// catches that. A shared-input version of this test passes against the broken
/// axis, which is why the inputs below are perturbed per token.
#[test]
fn the_batched_routed_experts_agree_with_the_single_token_path() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP the_batched_routed_experts_agree_with_the_single_token_path: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_batched_routed_experts_agree_with_the_single_token_path: no device.");
        return;
    };
    use ds4_metal::v41_bridge::RoutedExpert;

    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);
    let gate_expert_bytes = (d as usize / 256) * 66 * ff as usize;
    let down_expert_bytes = (ff as usize / 256) * 84 * d as usize;

    let layer = 0u32;
    let base = ffn_norm_fixture(layer);

    // The same route at layer 0, re-derived rather than copied.
    let (wgi, _) = v41_gpu::tensor_bytes(
        &g,
        bytes,
        &format!("blk.{layer}.ffn_gate_inp.weight"),
        GgmlType::F32,
    )
    .expect("ffn_gate_inp");
    let logits = bridge.matmul_f32(wgi, d, n_expert, &base).expect("router matvec");
    let bias =
        v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.exp_probs_b.bias")).expect("bias");
    let sel = bridge
        .router_select(&logits, &bias, used, EXPERT_WEIGHT_SCALE, None, carry::Buffers::None)
        .expect("router")
        .0
        .resolve();

    let whole = |name: &str, ty| {
        v41_gpu::tensor_bytes(&g, bytes, name, ty).unwrap_or_else(|e| panic!("{name}: {e}")).0
    };
    let (ge, ue, de) = (
        whole("blk.0.ffn_gate_exps.weight", GgmlType::IQ2_XXS),
        whole("blk.0.ffn_up_exps.weight", GgmlType::IQ2_XXS),
        whole("blk.0.ffn_down_exps.weight", GgmlType::Q2_K),
    );
    fn at(t: &[u8], stride: usize, e: i32) -> &[u8] {
        let o = e as usize * stride;
        &t[o..o + stride]
    }
    let experts: Vec<RoutedExpert> = sel
        .selected
        .iter()
        .map(|&e| RoutedExpert {
            gate: at(ge, gate_expert_bytes, e),
            up: at(ue, gate_expert_bytes, e),
            down: at(de, down_expert_bytes, e),
        })
        .collect();

    // Each token is a real row perturbed differently. Token 0 is the fixture
    // input untouched, so the batch call also covers the pinned case.
    //
    // The default is 3. `DS4_BENCH_TOKENS` widens it, because the token axis on
    // THIS entry point is a resident-binding (`slots6`) kernel pair, which is a
    // different pair from the one `routed_moe_ids_batch` publishes, and a
    // different pair has to earn its own width. 8 is the width the probe on the
    // other entry reached; nothing here reuses that measurement.
    let n_tokens = std::env::var("DS4_BENCH_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3usize);
    assert!(n_tokens >= 1, "DS4_BENCH_TOKENS must be >= 1");
    let mut x = vec![0.0f32; n_tokens * d as usize];
    for t in 0..n_tokens {
        for i in 0..d as usize {
            x[t * d as usize + i] = base[i] * (1.0 + 0.05 * t as f32) + 0.001 * t as f32;
        }
    }
    // Route weights per token, also distinct: the pair kernel folds them into
    // mid, so a wrong token stride shows up here too.
    let mut weights = vec![0.0f32; n_tokens * used as usize];
    for t in 0..n_tokens {
        for s in 0..used as usize {
            weights[t * used as usize + s] = sel.weights[s] * (1.0 + 0.02 * t as f32);
        }
    }

    let batched = bridge
        .routed_moe_slots6_batch(
            &experts,
            &x,
            &weights,
            ff,
            d,
            n_expert,
            SWIGLU_CLAMP_EXP,
            n_tokens as u32,
        )
        .expect("batched routed MoE");
    assert_eq!(batched.out.len(), n_tokens * d as usize);
    assert_eq!(batched.mid.len(), n_tokens * used as usize * ff as usize);

    let mut outs: Vec<Vec<f32>> = Vec::new();
    for t in 0..n_tokens {
        let row = &x[t * d as usize..(t + 1) * d as usize];
        let w = &weights[t * used as usize..(t + 1) * used as usize];
        let one = bridge
            .routed_moe_slots6(&experts, row, w, ff, d, n_expert, SWIGLU_CLAMP_EXP)
            .expect("single-token routed MoE");
        let got = &batched.out[t * d as usize..(t + 1) * d as usize];
        assert_eq!(
            hash(got),
            hash(&one.out),
            "token {t}: the batch form disagrees with the single-token form. The suspect is the \
             token axis: pair takes it on z (iid1 = tgpig.z / nei0) and sum6 on y (token = \
             tgpig.y), so widening the wrong axis, or only one of them, leaves this token reading \
             token 0's slots."
        );
        // Bit-equality, not hash-equality. On these kernels the token count
        // changes the GRID, not an accumulator tiling, so a batch row has no
        // licence to differ from its serial counterpart even in the last bit.
        // The base path's K-batched kernels DO carry such a licence (~1e-3/row
        // fp32 non-associativity, documented in batched_decode.rs) -- this pair
        // is the one the served v41 path actually dispatches, and the served
        // path's gate is the exact one.
        {
            let diffs = got
                .iter()
                .zip(one.out.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let worst = got
                .iter()
                .zip(one.out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                diffs, 0,
                "token {t}: {diffs} of {} out values differ in their bits from the single-token \
                 call (worst |d| {worst:e}). The token axis is a separate grid axis, so bitwise \
                 agreement is the property to hold; a nonzero count here means the widening \
                 changed the accumulation, which the served 1/1 gate does not allow.",
                got.len()
            );
        }
        // The mid buffer too, since a correct out can in principle be reached
        // from a mis-strided mid only if the errors cancel.
        let m0 = t * used as usize * ff as usize;
        let m1 = (t + 1) * used as usize * ff as usize;
        assert_eq!(
            hash(&batched.mid[m0..m1]),
            hash(&one.mid),
            "token {t}: mid agrees in out but not in the buffer, so the token stride into mid is \
             wrong"
        );
        {
            let diffs = batched.mid[m0..m1]
                .iter()
                .zip(one.mid.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                diffs, 0,
                "token {t}: {diffs} of {} mid values differ in their bits from the single-token \
                 call, so the token stride into mid is merely close rather than exact",
                m1 - m0
            );
        }
        outs.push(one.out.clone());
    }

    // The tokens really are different, so the comparison above is not three
    // copies of one answer agreeing with each other.
    for a in 0..n_tokens {
        for b in (a + 1)..n_tokens {
            assert_ne!(
                hash(&outs[a]),
                hash(&outs[b]),
                "tokens {a} and {b} produce identical output, so the per-token inputs are not \
                 distinct and this test cannot see a collapsed token axis"
            );
        }
    }

    eprintln!(
        "routed MoE batch (slots6, resident bindings): {n_tokens} tokens agree with the \
         single-token path BIT-FOR-BIT (token 0 {:016x})",
        hash(&outs[0])
    );
}
