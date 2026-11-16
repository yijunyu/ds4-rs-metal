//! OUR emitted V4.1 kernels against the reference's, on the real model.
//!
//! Every other V4.1 gate runs the reference's own kernels, which is the right
//! first bar — it makes any difference a host bug. This is the next step: swap
//! ours in one kernel at a time and require the same bits.
//!
//! `DS4_V41_KERNELS=ours|antirez` switches the whole set and
//! `DS4_V41_KERNEL_<host name>=ours|antirez` overrides one, so a divergence
//! bisects to a name rather than to a library. The tests here do not use the
//! environment: it is process-wide and the test binary shares a process, so
//! they force the choice per handle instead.
//!
//! **Two of the twelve emitted kernels are driven here, and the reason the
//! other ten are not is recorded rather than left blank.**
//! `kernel_dsv41_engram_add` and `kernel_dsv41_pool2` both have a reference
//! row at a size this suite runs. `candidate_blocks` and `candidate_filter`
//! arm at position 2047 and up; `indexer_pack` is behind
//! `DS4_METAL_HAS_TENSOR` and absent on pre-M5 hardware; `carry_copy`,
//! `moe_packed_offsets`, `bf16_linear` and the two vision kernels are not on
//! the decode path these fixtures cover. Driving any of them would compare
//! nothing.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::{carry, ours_name, ExpertSpan, KernelSource, MoeExpertQuant, V41Bridge};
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

fn hash(v: &[f32]) -> u64 {
    v41_gpu::fnv1a64(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("DS4_V41_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".into());
    p.is_file().then_some(p)
}

/// The selector itself, and the naming rule it rests on.
#[test]
fn the_kernel_selector_defaults_to_his_and_names_ours_by_prefix() {
    assert_eq!(ours_name("kernel_dsv41_pool2"), "ds4_kernel_dsv41_pool2");
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP the_kernel_selector...: no bridge/device.");
        return;
    };
    // Absent an override, the reference's kernels are the default: the gates
    // that measure the port must not change meaning because a variable is set
    // somewhere.
    if std::env::var("DS4_V41_KERNELS").is_err()
        && std::env::var("DS4_V41_KERNEL_kernel_dsv41_pool2").is_err()
    {
        assert_eq!(
            bridge.source_for("kernel_dsv41_pool2"),
            KernelSource::Antirez,
            "the default kernel source is not the reference's"
        );
    }
    bridge.force_kernel_source(Some(KernelSource::Ours));
    assert_eq!(bridge.source_for("kernel_dsv41_pool2"), KernelSource::Ours);
    bridge.force_kernel_source(None);

    // Our emitted library must actually be baked, and must carry a counterpart
    // for everything this file claims to swap.
    assert!(
        bridge.has_ours(),
        "no emitted V4.1 library is baked, so nothing here would be comparing our kernels"
    );
    for name in V41Bridge::swappable_kernels() {
        bridge
            .ours_pipeline(name)
            .unwrap_or_else(|e| panic!("our counterpart of {name} does not build: {e}"));
    }
    // And a kernel we have no counterpart for must REFUSE rather than fall
    // back to his, or `ours` mode would quietly measure his kernel.
    let err = bridge.ours_pipeline("kernel_rms_norm_f32_4").expect_err(
        "ours_pipeline returned something for a kernel our library does not have, which means \
         a missing counterpart can fall back silently",
    );
    assert!(
        err.to_string().contains("not in our emitted library"),
        "the refusal does not say the counterpart is missing: {err}"
    );
}

/// `kernel_dsv41_engram_add`, ours against his, at both engram layers.
#[test]
fn our_engram_add_is_bit_identical_to_his() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP our_engram_add_is_bit_identical_to_his: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP our_engram_add_is_bit_identical_to_his: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let eps = v41_gpu::EXPECTED.rms_eps;

    for (layer, rows, residual) in [
        (
            1u32,
            floats(include_bytes!("v41_ref/engram/pos0_layer1_engram_rows.f32")),
            floats(include_bytes!("v41_ref/engram/pos0_layer0_residual.f32")),
        ),
        (
            14,
            floats(include_bytes!("v41_ref/engram/pos0_layer14_engram_rows.f32")),
            floats(include_bytes!("v41_ref/engram/pos0_layer13_residual.f32")),
        ),
    ] {
        // The projection stays on his kernel: this gate is about one kernel.
        let (w, _) = v41_gpu::tensor_bytes(
            &g,
            bytes,
            &format!("blk.{layer}.engram_kv.weight"),
            GgmlType::F16,
        )
        .expect("engram_kv");
        let mut kv = bridge.matmul_f16(w, rows.len() as u32, 5 * d, &rows).expect("projection");
        bridge.bf16_round(&mut kv).expect("bf16");
        let qn = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.engram_q_norm.weight"))
            .expect("q_norm");
        let kn = v41_gpu::read_f32_tensor(&g, bytes, &format!("blk.{layer}.engram_k_norm.weight"))
            .expect("k_norm");

        bridge.force_kernel_source(Some(KernelSource::Antirez));
        let his = bridge.engram_add(&residual, &kv, &qn, &kn, d, eps).expect("his");
        bridge.force_kernel_source(Some(KernelSource::Ours));
        let ours = bridge.engram_add(&residual, &kv, &qn, &kn, d, eps).expect("ours");
        bridge.force_kernel_source(None);

        let (_, want) = stage_row(0, layer, "engram_residual").expect("engram_residual row");
        assert_eq!(hash(&his), want, "layer {layer}: his own kernel no longer matches the fixture");
        assert_eq!(
            hash(&ours),
            want,
            "layer {layer}: OUR engram_add differs from the reference: ours {:016x}, his \
             {want:016x}. The emitter flattens (token, lane) into the threadgroup index, so the \
             grid is 4 * rows groups of 32 rather than his 2D (rows, 4) — a grid that leaves \
             `row` at 0 computes lane 0 four times over and races on one output row.",
            hash(&ours)
        );
        eprintln!("layer {layer} engram_add: ours == his == {:016x}", hash(&ours));
    }
}

/// `kernel_dsv41_pool2`, ours against his, at the one position it fires.
#[test]
fn our_pool2_is_bit_identical_to_his() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP our_pool2_is_bit_identical_to_his: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP our_pool2_is_bit_identical_to_his: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, kv_lora) = (shape.d_embd, shape.head_dim);
    let f16 = |name: &str| {
        v41_gpu::tensor_bytes(&g, bytes, &format!("blk.2.{name}"), GgmlType::F16)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .0
    };

    let norm1 = floats(include_bytes!("v41_ref/index/pos1_layer2_attn_norm.f32"));
    let prev_kv = floats(include_bytes!("v41_ref/index/pos0_layer2_pool_kv.f32"));
    let prev_score = floats(include_bytes!("v41_ref/index/pos0_layer2_pool_score.f32"));
    let kv1 =
        bridge.matmul_f16(f16("attn_compressor_kv.weight"), d, kv_lora, &norm1).expect("kv");
    let score1 = bridge
        .matmul_f16(f16("attn_compressor_gate.weight"), d, kv_lora, &norm1)
        .expect("score");

    bridge.force_kernel_source(Some(KernelSource::Antirez));
    let his = bridge
        .pool2(&kv1, &score1, &prev_kv, &prev_score, kv_lora, 1)
        .expect("his")
        .expect("a pooled row");
    bridge.force_kernel_source(Some(KernelSource::Ours));
    let ours = bridge
        .pool2(&kv1, &score1, &prev_kv, &prev_score, kv_lora, 1)
        .expect("ours")
        .expect("a pooled row");
    // Even positions produce nothing on either kernel, since `pairs` is 0 and
    // neither is dispatched at all.
    assert!(
        bridge
            .pool2(&prev_kv, &prev_score, &prev_kv, &prev_score, kv_lora, 0)
            .expect("ours at an even position")
            .is_none(),
        "our pool2 produced a row at an even position"
    );
    bridge.force_kernel_source(None);

    let (_, want) = stage_row(1, 2, "pool_latent").expect("pool_latent row");
    assert_eq!(hash(&his), want, "his own kernel no longer matches the fixture");
    assert_eq!(
        hash(&ours),
        want,
        "OUR pool2 differs from the reference: ours {:016x}, his {want:016x}. The emitter \
         flattens the whole (x, y) grid into `gid = row * tcount + tid`, so the dispatch has to \
         cover width * pairs threads; one threadgroup of 256 computes half of a 512-wide row \
         and leaves the rest as it found it.",
        hash(&ours)
    );
    eprintln!("pool2: ours == his == {:016x} over {} floats", hash(&ours), ours.len());
}

/// In `ours` mode, nothing silently falls back to his kernel.
///
/// The Qwen3.8 port's lesson, applied: record every pipeline a run takes and
/// fail if a swappable kernel came from the reference's library. Without this a
/// missing counterpart, a misspelt name or an unported argument shape reads as
/// a passing `ours` run that measured his kernel.
#[test]
fn ours_mode_takes_no_kernel_from_his_library() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP ours_mode_takes_no_kernel_from_his_library: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP ours_mode_takes_no_kernel_from_his_library: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let d = shape.d_embd;
    let eps = v41_gpu::EXPECTED.rms_eps;

    bridge.force_kernel_source(Some(KernelSource::Ours));
    // Drive both swappable kernels once.
    let rows = floats(include_bytes!("v41_ref/engram/pos0_layer1_engram_rows.f32"));
    let residual = floats(include_bytes!("v41_ref/engram/pos0_layer0_residual.f32"));
    let (w, _) =
        v41_gpu::tensor_bytes(&g, bytes, "blk.1.engram_kv.weight", GgmlType::F16).expect("kv");
    let mut kv = bridge.matmul_f16(w, rows.len() as u32, 5 * d, &rows).expect("projection");
    bridge.bf16_round(&mut kv).expect("bf16");
    let qn = v41_gpu::read_f32_tensor(&g, bytes, "blk.1.engram_q_norm.weight").expect("q");
    let kn = v41_gpu::read_f32_tensor(&g, bytes, "blk.1.engram_k_norm.weight").expect("k");
    bridge.engram_add(&residual, &kv, &qn, &kn, d, eps).expect("engram");
    let prev = vec![0.5f32; shape.head_dim as usize];
    bridge
        .pool2(&prev, &prev, &prev, &prev, shape.head_dim, 1)
        .expect("pool2")
        .expect("a row");
    // And the MoE pair, which only the `_id_` path reaches.
    let ffn_norm = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    let offset_of = |name: &str| -> usize {
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == format!("blk.2.{name}.weight"))
            .unwrap_or_else(|| panic!("no {name}"));
        (g.tensor_data_offset + t.offset) as usize
    };
    let selected: Vec<i32> = (0..shape.n_expert_used as i32).collect();
    let weights = vec![0.25f32; shape.n_expert_used as usize];
    bridge
        .routed_moe_ids(
                MoeExpertQuant::default(),
            ExpertSpan { bytes, offset: offset_of("ffn_gate_exps") },
            ExpertSpan { bytes, offset: offset_of("ffn_up_exps") },
            ExpertSpan { bytes, offset: offset_of("ffn_down_exps") },
            &selected,
            0,
            &ffn_norm,
            &weights,
            shape.n_ff_exp,
            d,
            shape.n_expert,
            10.0, None
        )
        .expect("routed moe");
    bridge.force_kernel_source(None);

    let (ours, his) = bridge.sources_taken();
    for name in V41Bridge::swappable_kernels() {
        assert!(
            ours.iter().any(|n| n == name),
            "{name} was not recorded as taken from our library; the swap did not happen"
        );
        assert!(
            !his.iter().any(|n| n == name),
            "{name} fell back to the reference's library inside an `ours` run"
        );
    }
    eprintln!("ours mode took {ours:?} from our library and {his:?} from his");
}

/// Our two emitted MoE kernels, against his, through the `_id_` path.
///
/// These are the other two emitted kernels with a reference row. They only run
/// on the `_id_` addressing — the `slots6` and `addr` variants his streaming
/// engine takes have no emitted counterpart — so this drives
/// `routed_moe_ids`, which `v41_long_context` has already shown produces his
/// `moe_routed` row.
///
/// `mid` is the comparison that matters, and `out`. The gate and up buffers are
/// not per-slot on this path: both kernels write them at `i11 * ne0` with
/// `i11 = idx % ne11` and `ne11` is 1 on the gate side, so all six slots
/// collapse onto row 0. Our emitted kernel reproduces that collapse, which is
/// faithful rather than convenient — it is checked here so a later emitter
/// change that "fixes" it shows up.
#[test]
fn our_moe_id_kernels_are_bit_identical_to_his() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP our_moe_id_kernels_are_bit_identical_to_his: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP our_moe_id_kernels_are_bit_identical_to_his: no bridge/device.");
        return;
    };
    const LONG: &str = include_str!("v41_ref/long/layer2_stages.tsv");
    let long_row = |stage: &str| -> (u32, u64) {
        LONG.lines()
            .find_map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                if f.len() < 5 || f[2] != stage || f[0] != "15" {
                    return None;
                }
                Some((f[3].parse().ok()?, u64::from_str_radix(f[4], 16).ok()?))
            })
            .unwrap_or_else(|| panic!("no {stage} row at position 15"))
    };

    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    let ffn_norm = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    assert_eq!(hash(&ffn_norm), long_row("ffn_norm").1, "the checked-in ffn_norm is stale");

    // The route, on his kernels: this gate is about the two MoE kernels.
    let logits = bridge
        .matmul_f32(
            v41_gpu::tensor_bytes(&g, bytes, "blk.2.ffn_gate_inp.weight", GgmlType::F32)
                .expect("ffn_gate_inp")
                .0,
            d,
            n_expert,
            &ffn_norm,
        )
        .expect("router matvec");
    let bias = v41_gpu::read_f32_tensor(&g, bytes, "blk.2.exp_probs_b.bias").expect("bias");
    let sel = bridge.router_select(&logits, &bias, used, 1.5, None, carry::Buffers::None).expect("router").0.resolve();

    let offset_of = |name: &str| -> usize {
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == format!("blk.2.{name}.weight"))
            .unwrap_or_else(|| panic!("no {name}"));
        (g.tensor_data_offset + t.offset) as usize
    };
    let (go, uo, dgo) =
        (offset_of("ffn_gate_exps"), offset_of("ffn_up_exps"), offset_of("ffn_down_exps"));

    let run = |source: KernelSource| {
        bridge.force_kernel_source(Some(source));
        let r = bridge
            .routed_moe_ids(
                MoeExpertQuant::default(),
                ExpertSpan { bytes, offset: go },
                ExpertSpan { bytes, offset: uo },
                ExpertSpan { bytes, offset: dgo },
                &sel.selected, 0, &ffn_norm, &sel.weights, ff, d, n_expert, 10.0, None
            )
            .expect("routed moe");
        bridge.force_kernel_source(None);
        r
    };
    let his = run(KernelSource::Antirez);
    let ours = run(KernelSource::Ours);

    let (_, want) = long_row("moe_routed");
    assert_eq!(hash(&his.out), want, "his own kernels no longer match the fixture");
    assert_eq!(
        hash(&ours.out),
        want,
        "OUR routed MoE output differs from the reference: ours {:016x}, his {want:016x}. The \
         emitter takes the argument struct's fields as separate `constant` bindings, so a \
         missing or mis-ordered scalar is the first suspect; the grid and NSG are the same.",
        hash(&ours.out)
    );
    assert_eq!(
        hash(&ours.mid),
        hash(&his.mid),
        "ours and his disagree on mid, the per-slot intermediate the down pass reads"
    );
    // The gate/up collapse is reproduced, not fixed: five of six slots zero.
    for (what, v) in [("gate", &ours.gate), ("up", &ours.up)] {
        let zero_slots = (0..used as usize)
            .filter(|k| v[k * ff as usize..(k + 1) * ff as usize].iter().all(|x| *x == 0.0))
            .count();
        assert_eq!(
            zero_slots,
            used as usize - 1,
            "our kernel left {zero_slots} of {used} {what} slots zero; his collapses all six \
             onto row 0 through `i11 = idx % ne11`, and ours must do the same to be faithful"
        );
    }
    eprintln!(
        "MoE _id_ pair: ours == his == {:016x}, and mid agrees too",
        hash(&ours.out)
    );
}
