//! Our routed-MoE kernels against the reference's, on whatever V4.1 model is here.
//!
//! `v41_our_kernels` already compares both against checked-in output hashes, and
//! that is the stronger gate — but those hashes were recorded against one
//! specific export, so the test cannot run on a different one. Selecting the
//! expert kernels per layer by quant type is exactly the kind of refactor that
//! wants a check which travels, so this one asserts only what is
//! model-independent: **the two kernel sources must produce identical bytes on
//! the same weights and the same input.**
//!
//! It is the regression test for the per-layer selection. `MoeExpertQuant`
//! replaced two hardcoded kernel names and two hardcoded block sizes (66 and
//! 84); `v41_moe_quant_table` pins the resolved values equal to those literals,
//! and this pins the output they produce.
#![cfg(target_os = "macos")]

use ds4_engine::gguf::{GgmlType, GgufFile};
use ds4_metal::v41_bridge::{carry, ExpertSpan, KernelSource, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::{self, V41Shape};

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn hash(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn gguf_path() -> Option<std::path::PathBuf> {
    for p in [
        std::env::var("DS4_V41_GGUF").ok(),
        Some("/Volumes/T7 Shield/ds4-v41/DeepSeek-V4.1-Flash-Q2.gguf".to_string()),
        Some(
            "/Volumes/Data/deepseek-v41-1017-experiment/\
             DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf"
                .to_string(),
        ),
    ]
    .into_iter()
    .flatten()
    {
        let p = std::path::PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

#[test]
fn the_two_moe_id_kernel_sources_agree_byte_for_byte() {
    let Some(path) = gguf_path() else {
        eprintln!("SKIP: no V4.1 GGUF.");
        return;
    };
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
    };
    let g = GgufFile::open(&path).expect("open");
    let shape = V41Shape::from_gguf(&g).expect("shape");
    let src = ds4_engine::layer_view::MmapSource::open(&path).expect("mmap");
    let bytes = src.as_slice();
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    // Any input will do: both sources see the same one. This is a real
    // activation rather than noise so the SwiGLU clamp is exercised.
    let ffn_norm = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    assert_eq!(ffn_norm.len(), d as usize, "the checked-in activation is the wrong width");

    let quant = MoeExpertQuant::default();
    // The refactor must resolve the names that were hardcoded here before it.
    assert_eq!(quant.pair_kernel(d).unwrap().0, "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32");
    assert_eq!(quant.sum6_kernel(ff).unwrap().0, "kernel_mul_mv_id_q2_K_sum6_f32");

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

    // The types this layer actually holds, so the test cannot silently compare
    // the default against weights it does not describe.
    for (name, want) in [
        ("ffn_gate_exps", quant.gate_up),
        ("ffn_up_exps", quant.gate_up),
        ("ffn_down_exps", quant.down),
    ] {
        let t = g.tensors.iter().find(|t| t.name == format!("blk.2.{name}.weight")).unwrap();
        if t.ttype != want {
            eprintln!(
                "SKIP: this export has blk.2.{name} as {:?}, not the default {want:?}; \
                 the per-layer selection is what makes that legal, but the reference \
                 library has no kernel for it to compare against.",
                t.ttype
            );
            return;
        }
    }

    let run = |source: KernelSource| {
        bridge.force_kernel_source(Some(source));
        let r = bridge
            .routed_moe_ids(
                quant,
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

    assert_eq!(
        hash(&ours.out),
        hash(&his.out),
        "our routed MoE output differs from the reference on the same weights: \
         ours {:016x}, his {:016x}",
        hash(&ours.out),
        hash(&his.out)
    );
    assert_eq!(
        hash(&ours.mid),
        hash(&his.mid),
        "the fused SwiGLU intermediates differ: ours {:016x}, his {:016x}",
        hash(&ours.mid),
        hash(&his.mid)
    );
    // Anti-vacuity: two empty or all-zero buffers would compare equal.
    assert!(ours.out.len() == d as usize, "output is {} floats, not {d}", ours.out.len());
    assert!(
        ours.out.iter().any(|v| *v != 0.0 && v.is_finite()),
        "the output is all zero or non-finite, so the comparison proved nothing"
    );
    eprintln!(
        "ours == his == {:016x} over {} floats, on {}",
        hash(&ours.out),
        ours.out.len(),
        path.file_name().unwrap().to_string_lossy()
    );
}
