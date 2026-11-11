//! One IQ2_XS block, one row, through the fused pair kernel.
//!
//! The whole-row gate fails; this isolates the smallest unit: a single 74-byte
//! block in gate expert 0, row 0, with every other block zeroed and a unit
//! activation over its 256 values. The expected value is the CPU decode of that
//! block dotted with the activation.
#![cfg(target_os = "macos")]

use ds4_engine::glm5_stream::{dequant_iq2_xs, ShardedGguf};
use ds4_metal::v41_bridge::{ExpertSpan, MoeExpertQuant, V41Bridge};
use std::path::PathBuf;

const QK_K: usize = 256;
const CLAMP: f32 = 10.0;

fn first_shard() -> PathBuf {
    std::env::var("DS4_V41_CODER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
        .join("DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf")
}

#[test]
fn one_iq2_xs_block_matches_the_cpu_decode() {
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
    let shape = ds4_metal::v41_gpu::V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff) = (shape.d_embd, shape.n_ff_exp);
    let (bytes, off) = g
        .shard_and_offset("blk.39.ffn_gate_exps.weight")
        .expect("layer 39 gate");
    let block = &bytes[off..off + 74];

    let row_bytes = (d as usize / QK_K) * 74;
    let gate_expert = row_bytes * ff as usize;
    let down_expert = row_bytes * d as usize;
    let mut gate = vec![0u8; gate_expert];
    gate[..74].copy_from_slice(block);
    let up = vec![0u8; gate_expert];
    let down = vec![0u8; down_expert];
    let gs = ExpertSpan { bytes: &gate, offset: 0 };
    let us = ExpertSpan { bytes: &up, offset: 0 };
    let ds = ExpertSpan { bytes: &down, offset: 0 };

    let mut x = vec![0f32; d as usize];
    for v in &mut x[..QK_K] {
        *v = 1.0;
    }
    let moe = bridge
        .routed_moe_ids(
            MoeExpertQuant { gate_up: ds4_engine::gguf::GgmlType::IQ2_XS, down: ds4_engine::gguf::GgmlType::IQ2_XS },
            gs, us, ds, &[0], 0, &x, &[1.0], ff, d, 1, CLAMP, None,
        )
        .expect("single-block routed MoE");

    eprintln!("block hex: {}", block.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let cpu = dequant_iq2_xs(block);
    assert_eq!(cpu.len(), QK_K);
    let want: f64 = cpu.iter().map(|v| *v as f64).sum();
    let got = moe.gate[0] as f64;
    let err = (got - want).abs() / want.abs().max(1e-6);
    assert!(err < 2e-3, "one block: got {got:.9}, want {want:.9} ({err:.3e})");
    eprintln!("one block: got {got:.9}, want {want:.9}");
}

#[test]
fn one_iq2_xs_down_block_matches_the_cpu_decode() {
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
    let shape = ds4_metal::v41_gpu::V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff) = (shape.d_embd, shape.n_ff_exp);
    let (_, doff) = g
        .shard_and_offset("blk.39.ffn_down_exps.weight")
        .expect("layer 39 down");
    let dbytes = &g.shard_and_offset("blk.39.ffn_down_exps.weight").unwrap().0[doff..doff + 74];
    let row_bytes = (d as usize / QK_K) * 74;
    let down_expert = row_bytes * d as usize;
    let mut down = vec![0u8; down_expert];
    down[..74].copy_from_slice(dbytes);
    let ds = ExpertSpan { bytes: &down, offset: 0 };

    let (gbytes, goff) = g.shard_and_offset("blk.39.ffn_gate_exps.weight").unwrap();
    let (ubytes, uoff) = g.shard_and_offset("blk.39.ffn_up_exps.weight").unwrap();
    let gate_expert = row_bytes * ff as usize;
    let gs = ExpertSpan { bytes: gbytes, offset: goff };
    let us = ExpertSpan { bytes: ubytes, offset: uoff };
    let mut x = vec![0f32; d as usize];
    for v in &mut x[..QK_K] { *v = 1.0; }
    let selected = [0i32; 6];
    let weights = [1.0f32; 6];
    let moe = bridge
        .routed_moe_ids(
            MoeExpertQuant { gate_up: ds4_engine::gguf::GgmlType::IQ2_XS, down: ds4_engine::gguf::GgmlType::IQ2_XS },
            gs, us, ds, &selected, 0, &x, &weights, ff, d, 1, CLAMP, None,
        )
        .expect("single-down-block routed MoE");
    let cpu = dequant_iq2_xs(dbytes);
    let want: f64 = (0..QK_K).map(|j| cpu[j] as f64 * moe.mid[j] as f64).sum::<f64>() * 6.0;
    let got = moe.out[0] as f64;
    let err = (got - want).abs() / want.abs().max(1e-6);
    assert!(err < 2e-3, "one down block: got {got:.9}, want {want:.9} ({err:.3e})");
    eprintln!("one down block: got {got:.9}, want {want:.9}");
}
