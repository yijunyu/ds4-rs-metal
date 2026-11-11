//! The IQ2_XS fused kernels against a CPU decode of the same rows.
//!
//! Round 6 mapped these kernels and the Coder one-token output changed from
//! "I" to "The". This gate isolates the math before the serving path is allowed
//! to select them: layer 39 of the GSQ-RCO Coder export is IQ2_XS throughout.
#![cfg(target_os = "macos")]

use ds4_engine::glm5_stream::{dequant_iq2_xs, ShardedGguf};
use ds4_metal::v41_bridge::{ExpertSpan, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::V41Shape;
use std::path::PathBuf;

const QK_K: usize = 256;
const CLAMP: f32 = 10.0;

fn first_shard() -> PathBuf {
    std::env::var("DS4_V41_CODER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
        .join("DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf")
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[test]
fn layer_39_iq2_xs_matches_a_cpu_decode() {
    let path = first_shard();
    if !path.exists() {
        eprintln!("SKIP: no Coder shard set at {}", path.display());
        return;
    }
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    let g = ShardedGguf::open(&path).expect("open the shard set");
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff, n_expert) = (shape.d_embd, shape.n_ff_exp, shape.n_expert);
    let layer = 39u32;
    let (gate_ty, up_ty, down_ty) = ds4_metal::v41_gpu::V41Source::Sharded(&g)
        .expert_types(layer as usize)
        .expect("layer 39 types");
    assert_eq!(
        (gate_ty, up_ty, down_ty),
        (ds4_engine::gguf::GgmlType::IQ2_XS, ds4_engine::gguf::GgmlType::IQ2_XS, ds4_engine::gguf::GgmlType::IQ2_XS),
        "layer 39 is meant to be IQ2_XS throughout"
    );

    let x = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    assert_eq!(x.len(), d as usize, "activation width");
    let selected = [0i32, 1, 2, 3, 4, 5];
    let weights = [1.0f32; 6];
    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.{layer}.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap();
        ExpertSpan { bytes, offset }
    };
    let moe = bridge
        .routed_moe_ids(
            MoeExpertQuant { gate_up: gate_ty, down: down_ty },
            span("ffn_gate_exps"),
            span("ffn_up_exps"),
            span("ffn_down_exps"),
            &selected,
            layer,
            &x,
            &weights,
            ff,
            d,
            n_expert,
            CLAMP,
            None,
        )
        .expect("IQ2_XS routed MoE");

    let row_bytes = (d as usize / QK_K) * 74;
    let expert_bytes = row_bytes * ff as usize;
    let decode_row = |sp: &ExpertSpan<'_>, expert: usize, row: usize| -> Vec<f32> {
        let at = sp.offset + expert * expert_bytes + row * row_bytes;
        dequant_iq2_xs(&sp.bytes[at..at + row_bytes])
    };

    // mid rows: pair kernel.
    const ROWS: &[usize] = &[0, 1, 7, 8, 1000, 2303];
    let mut worst = 0f64;
    for (slot, &e) in selected.iter().enumerate() {
        for &row in ROWS {
            let wg = decode_row(&span("ffn_gate_exps"), e as usize, row);
            let wu = decode_row(&span("ffn_up_exps"), e as usize, row);
            let (mut sg, mut su) = (0f64, 0f64);
            for i in 0..d as usize {
                sg += wg[i] as f64 * x[i] as f64;
                su += wu[i] as f64 * x[i] as f64;
            }
            let g = sg.min(CLAMP as f64);
            let u = su.clamp(-(CLAMP as f64), CLAMP as f64);
            let want = (g / (1.0 + (-g).exp())) * u;
            let got = moe.mid[slot * ff as usize + row] as f64;
            let err = (got - want).abs() / want.abs().max(1e-4);
            assert!(err < 2e-3, "slot {slot} expert {e} row {row}: got {got}, want {want} ({err:.3e})");
            worst = worst.max(err);
        }
    }
    eprintln!("worst mid relative error: {worst:.3e}");

    // out rows: sum6 kernel, against a CPU mid built from the same rows.
    let mut cpu_mid = vec![0f32; 6 * ff as usize];
    for (slot, &e) in selected.iter().enumerate() {
        for row in 0..ff as usize {
            let wg = decode_row(&span("ffn_gate_exps"), e as usize, row);
            let wu = decode_row(&span("ffn_up_exps"), e as usize, row);
            let (mut sg, mut su) = (0f64, 0f64);
            for i in 0..d as usize {
                sg += wg[i] as f64 * x[i] as f64;
                su += wu[i] as f64 * x[i] as f64;
            }
            let g = sg.min(CLAMP as f64);
            let u = su.clamp(-(CLAMP as f64), CLAMP as f64);
            cpu_mid[slot * ff as usize + row] = ((g / (1.0 + (-g).exp())) * u) as f32;
        }
    }
    // The down tensor's rows are `ff` wide, not `d`: its row stride is
    // (ff/256)*74, not the gate/up (d/256)*74. Using the gate stride here was
    // the bug in the earlier out oracle, not in the kernel.
    let down_row_bytes = (ff as usize / QK_K) * 74;
    let down_expert_bytes = down_row_bytes * d as usize;
    let decode_down = |sp: &ExpertSpan<'_>, expert: usize, row: usize| -> Vec<f32> {
        let at = sp.offset + expert * down_expert_bytes + row * down_row_bytes;
        dequant_iq2_xs(&sp.bytes[at..at + down_row_bytes])
    };
    let mut worst_out = 0f64;
    for out_row in [0usize, 1, 7, 8, 5119] {
        let mut want = 0f64;
        for (slot, &e) in selected.iter().enumerate() {
            let wd = decode_down(&span("ffn_down_exps"), e as usize, out_row);
            for j in 0..ff as usize {
                want += wd[j] as f64 * moe.mid[slot * ff as usize + j] as f64;
            }
        }
        let got = moe.out[out_row] as f64;
        let err = (got - want).abs() / want.abs().max(1e-4);
        assert!(err < 5e-3, "out row {out_row}: got {got}, want {want} ({err:.3e})");
        worst_out = worst_out.max(err);
    }
    eprintln!("worst out relative error: {worst_out:.3e}");
}
