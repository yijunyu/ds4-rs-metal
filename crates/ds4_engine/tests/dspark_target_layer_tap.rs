//! DSpark target-layer tap — correctness gate.
//!
//! Validates the gated `DSPARK_TAP` (decode_step.rs) against the independent
//! `LAYER_RESID_CAPTURE` oracle on the CPU reference decode
//! (`decode_step_with_attn`, `CpuDispatcher × CpuAttentionDispatcher`).
//!
//! The tap, after a decode token, yields `main_hidden` = concat of the
//! hc-mean-collapsed `[d]` residuals AFTER each DSpark target layer. The oracle
//! `LAYER_RESID_CAPTURE` independently records `after_ffn_hc` (= the same output
//! residual) for ONE target layer per run. We assert, per target layer, that the
//! tap's collapsed `[d]` slice EQUALS `hc_mean_collapse(oracle.after_ffn_hc)` —
//! proving the tap selects the right layer, collapses correctly (mean over the
//! `n_hc` copies), and concatenates in target order.
//!
//! Production uses `dspark::consts::TARGET_LAYER_IDS = [40,41,42]` on the 64-layer
//! V4-Flash; a unit test cannot afford 43 layers, so the target layer indices are
//! a parameter set small here (`[1,2,3]` on a 5-layer synthetic model), exactly
//! as the oracle's own target-layer capture is exercised. The Metal start-of-
//! next-layer readback (resident-chain path) is covered by the existing residual-
//! readback tests + the `DSPARK_TAP` residency-hazard doc — not unit-testable
//! cheaply without the 80GB model.

use ds4_engine::attn_dispatch::{AttnLayerWeights, CpuAttentionDispatcher, LayerParams};
use ds4_engine::decode_step::{
    decode_step_with_attn, dspark_tap_arm, dspark_tap_disarm, dspark_tap_take_main_hidden,
    hc_mean_collapse, AttnStepState, ComposedLayerWeights, ComposedModelWeights, DecodeConfig,
    LayerWeights, DSPARK_TAP, LAYER_RESID_CAPTURE,
};
use ds4_engine::dispatch::CpuDispatcher;

fn synthetic_params() -> LayerParams {
    LayerParams {
        layer_idx: 0,
        d_embd: 4,
        n_hc: 2,
        n_head: 2,
        head_dim: 4,
        n_rot: 2,
        n_lora_q: 4,
        n_lora_kv: 4,
        hc_sinkhorn_iter: 1,
        hc_eps: 1e-6,
        rms_eps: 1e-6,
        rope_orig_ctx: 4096,
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0,
        rope_ext_factor: 0.0,
        rope_attn_factor: 1.0,
        compress_ratio: 1,
        n_out_group: 2,
    }
}

fn synthetic_attn_layer(params: LayerParams) -> AttnLayerWeights {
    let n_hc = params.n_hc as usize;
    let d_embd = params.d_embd as usize;
    let hc_dim = n_hc * d_embd;
    let mix_hc = 2 * n_hc + n_hc * n_hc;
    let q_dim = params.q_dim();
    let n_groups = params.n_out_group as usize;
    let group_dim = q_dim / n_groups;
    let n_lora_o = 3;
    let out_low_dim = n_groups * n_lora_o;
    let shared_dim = 3u32;
    let sd = shared_dim as usize;

    AttnLayerWeights {
        hc_attn_fn: vec![0.1; hc_dim * mix_hc],
        hc_attn_scale: vec![1.0; 3],
        hc_attn_base: vec![0.0; mix_hc],
        hc_ffn_fn: vec![0.1; hc_dim * mix_hc],
        hc_ffn_scale: vec![1.0; 3],
        hc_ffn_base: vec![0.0; mix_hc],
        hc_attn_fn_f16: Vec::new().into(),
        hc_ffn_fn_f16: Vec::new().into(),
        hc_norm_gamma: vec![1.0; d_embd],
        hc_ffn_norm_gamma: vec![1.0; d_embd],
        qkv_gamma_q: vec![1.0; params.n_lora_q as usize],
        qkv_gamma_kv: vec![1.0; params.n_lora_kv as usize],
        attn_q_a: vec![0.0; d_embd * params.n_lora_q as usize],
        attn_q_b: vec![0.0; (params.n_lora_q as usize) * q_dim],
        attn_kv: vec![0.0; d_embd * params.n_lora_kv as usize],
        attn_q_a_q8: Vec::new().into(),
        attn_q_b_q8: Vec::new().into(),
        attn_kv_q8: Vec::new().into(),
        w_o_a_q8: Vec::new().into(),
        w_o_b_q8: Vec::new().into(),
        w_shared_gate_q8: Vec::new().into(),
        w_shared_up_q8: Vec::new().into(),
        w_shared_down_q8: Vec::new().into(),
        w_o_a: vec![0.1; out_low_dim * group_dim],
        w_o_b: vec![0.2; d_embd * out_low_dim],
        attn_sinks: vec![-1e9; params.n_head as usize],
        w_shared_gate: vec![0.1; sd * d_embd],
        w_shared_up: vec![0.15; sd * d_embd],
        w_shared_down: vec![0.05; d_embd * sd],
        shared_dim,
        shared_clamp: 7.0,
        params,
        attn_compressor_kv: Vec::new(),
        attn_compressor_gate: Vec::new(),
        attn_compressor_ape: Vec::new(),
        attn_compressor_norm: Vec::new(),
        indexer_compressor_kv: Vec::new(),
        indexer_compressor_gate: Vec::new(),
        indexer_compressor_ape: Vec::new(),
        indexer_compressor_norm: Vec::new(),
        attn_compressor_kv_f16: Vec::new().into(),
        attn_compressor_gate_f16: Vec::new().into(),
        indexer_compressor_kv_f16: Vec::new().into(),
        indexer_compressor_gate_f16: Vec::new().into(),
        indexer_attn_q_b: Vec::new(),
        indexer_proj: Vec::new(),
        indexer_attn_q_b_f16: Vec::new().into(),
        indexer_proj_f16: Vec::new().into(),
    }
}

fn synthetic_moe_layer(d: usize) -> LayerWeights {
    let n_experts = 4;
    let n_used = 2;
    let d_ffn = d;
    let mut exp_w = vec![0.0f32; d * d];
    for i in 0..d {
        exp_w[i * d + i] = 1.0;
    }
    let mut stacked = Vec::with_capacity(n_experts * d * d);
    for _ in 0..n_experts {
        stacked.extend_from_slice(&exp_w);
    }
    LayerWeights {
        d_model: d,
        d_ffn: std::num::NonZeroUsize::new(d_ffn),
        n_experts,
        n_experts_used: n_used,
        attn_norm_gamma: vec![1.0; d],
        w_attn: vec![0.0; d * d],
        ffn_norm_gamma: vec![1.0; d],
        w_router: vec![0.5; n_experts * d],
        w_router_f16: Vec::new().into(),
        router_bias: vec![0.0; n_experts],
        w_gate_exps: stacked.clone(),
        w_up_exps: stacked.clone(),
        w_down_exps: stacked,
        routing_table: None,
    }
}

fn synthetic_composed(n_layers: usize, vocab: usize) -> ComposedModelWeights {
    let params = synthetic_params();
    let d = params.d_embd as usize;
    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        layers.push(ComposedLayerWeights {
            attn: synthetic_attn_layer(params),
            moe: synthetic_moe_layer(d),
        });
    }
    let mut lm_head = vec![0.0f32; vocab * d];
    for v in 0..vocab {
        lm_head[v * d + (v % d)] = 1.0;
    }
    ComposedModelWeights {
        layers,
        final_norm_gamma: vec![1.0; d],
        lm_head,
        lm_head_q8: Vec::new().into(),
        lm_head_q4: Vec::new(),
        vocab_size: vocab,
        d_model: d,
        output_hc_base: None,
        output_hc_fn: None,
        output_hc_scale: None,
    }
}

/// Run one CPU decode token over a fresh state; returns the (deterministic)
/// logits. `prep` runs before the decode (to arm taps for this run).
fn decode_once(model: &ComposedModelWeights, x: &[f32]) {
    let cfg = DecodeConfig::default();
    let raw_cap = 16u32;
    let mut state = AttnStepState::new(model, raw_cap);
    decode_step_with_attn(
        &CpuDispatcher,
        &CpuAttentionDispatcher,
        x.to_vec(),
        model,
        &mut state,
        &cfg,
        raw_cap,
    )
    .expect("cpu decode step");
}

#[test]
fn dspark_tap_matches_layer_resid_oracle() {
    // 5-layer synthetic model; target the 3 interior output layers [1,2,3]
    // (mirrors production [40,41,42] with small indices the test can afford).
    let model = synthetic_composed(5, 16);
    let d = model.d_model;
    let n_hc = model.layers[0].attn.params.n_hc as usize;
    let targets = [1usize, 2, 3];

    let x: Vec<f32> = (0..d).map(|i| (i as f32) * 0.125 - 0.5).collect();

    // ── Run 1: arm the tap (all targets) AND the oracle for targets[0]. ──
    dspark_tap_arm(&targets);
    LAYER_RESID_CAPTURE.with(|c| *c.borrow_mut() = (targets[0], Vec::new(), Vec::new()));
    decode_once(&model, &x);
    let main_hidden = dspark_tap_take_main_hidden().expect("tap must produce main_hidden");
    let oracle0 = LAYER_RESID_CAPTURE.with(|c| c.borrow().2.clone());
    LAYER_RESID_CAPTURE.with(|c| *c.borrow_mut() = (usize::MAX, Vec::new(), Vec::new()));

    assert_eq!(
        main_hidden.len(),
        targets.len() * d,
        "main_hidden must be [targets.len() * d]"
    );

    // The oracle's after_ffn_hc is the full [n_hc * d] residual.
    assert_eq!(
        oracle0.len(),
        n_hc * d,
        "oracle must capture full HC residual"
    );

    // ── Runs 2..: oracle for the remaining targets (decode is deterministic, so
    //    main_hidden from run 1 is reproducible — only the oracle target changes). ──
    let mut oracle: Vec<Vec<f32>> = vec![oracle0];
    for &t in &targets[1..] {
        LAYER_RESID_CAPTURE.with(|c| *c.borrow_mut() = (t, Vec::new(), Vec::new()));
        decode_once(&model, &x);
        oracle.push(LAYER_RESID_CAPTURE.with(|c| c.borrow().2.clone()));
        LAYER_RESID_CAPTURE.with(|c| *c.borrow_mut() = (usize::MAX, Vec::new(), Vec::new()));
    }

    // ── Compare per target: tap slice == hc_mean_collapse(oracle after_ffn_hc). ──
    let mut global_max_delta = 0f32;
    let mut nonzero_norm = false;
    for (i, &t) in targets.iter().enumerate() {
        assert_eq!(oracle[i].len(), n_hc * d, "oracle layer {t} residual shape");
        let oracle_collapsed = hc_mean_collapse(&oracle[i], n_hc, d);
        let tap_slice = &main_hidden[i * d..(i + 1) * d];
        let max_delta = oracle_collapsed
            .iter()
            .zip(tap_slice)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0f32, f32::max);
        global_max_delta = global_max_delta.max(max_delta);
        nonzero_norm |= tap_slice.iter().any(|&v| v != 0.0);
        assert!(
            max_delta < 1e-5,
            "tap layer {t}: max|Δ| {max_delta} vs oracle collapsed residual too large\n  tap={tap_slice:?}\n  oracle={oracle_collapsed:?}"
        );
    }
    assert!(
        nonzero_norm,
        "captured residual is all-zero — comparison would be degenerate (0==0)"
    );
    eprintln!(
        "DSPARK_TAP vs LAYER_RESID oracle: global max|Δ| = {global_max_delta:e} (3 target layers)"
    );
}

#[test]
fn dspark_tap_disarmed_is_no_op_and_decode_unchanged() {
    // The default decode path must be byte-unchanged when the tap is disarmed.
    let model = synthetic_composed(5, 16);
    let d = model.d_model;
    let x: Vec<f32> = (0..d).map(|i| (i as f32) * 0.0625 + 0.1).collect();
    let cfg = DecodeConfig::default();
    let raw_cap = 16u32;

    // Baseline: decode with the tap never armed.
    dspark_tap_disarm();
    let mut state_a = AttnStepState::new(&model, raw_cap);
    let logits_a = decode_step_with_attn(
        &CpuDispatcher,
        &CpuAttentionDispatcher,
        x.clone(),
        &model,
        &mut state_a,
        &cfg,
        raw_cap,
    )
    .expect("baseline decode");

    // take must yield None when disarmed (no capture, no state mutation).
    assert!(
        dspark_tap_take_main_hidden().is_none(),
        "disarmed tap must take None"
    );

    // Arm, decode, take — then decode again disarmed and assert byte-identical
    // logits to the baseline (the tap's capture closure must not perturb math).
    dspark_tap_arm(&[1usize, 2, 3]);
    let mut state_b = AttnStepState::new(&model, raw_cap);
    let logits_b = decode_step_with_attn(
        &CpuDispatcher,
        &CpuAttentionDispatcher,
        x.clone(),
        &model,
        &mut state_b,
        &cfg,
        raw_cap,
    )
    .expect("armed decode");
    let _ = dspark_tap_take_main_hidden();

    dspark_tap_disarm();
    let mut state_c = AttnStepState::new(&model, raw_cap);
    let logits_c = decode_step_with_attn(
        &CpuDispatcher,
        &CpuAttentionDispatcher,
        x,
        &model,
        &mut state_c,
        &cfg,
        raw_cap,
    )
    .expect("post-disarm decode");

    assert_eq!(
        logits_a, logits_b,
        "armed tap must not change decode logits"
    );
    assert_eq!(
        logits_a, logits_c,
        "disarm must restore byte-identical decode"
    );

    // DSPARK_TAP thread-local must be fully reset after disarm.
    DSPARK_TAP.with(|c| {
        let t = c.borrow();
        assert!(!t.armed && t.targets.is_empty() && t.captured.is_empty());
    });
}

#[test]
fn dspark_tap_missing_target_layer_yields_none() {
    // A target layer beyond the model's layer count is never captured → take None.
    let model = synthetic_composed(3, 16);
    let d = model.d_model;
    let x: Vec<f32> = (0..d).map(|i| i as f32 * 0.1).collect();
    dspark_tap_arm(&[0usize, 99]); // layer 99 does not exist
    decode_once(&model, &x);
    assert!(
        dspark_tap_take_main_hidden().is_none(),
        "an unreached target layer must make take_main_hidden return None"
    );
}
