//! Is our slots6 Q2_K sum6 byte-identical to upstream's, and what does it cost?
//!
//! Row 160 found the served routed MoE runs upstream's `slots6` pair AND sum6
//! with no `ds4_` implementation of either. Row 161 wrote the pair half and
//! measured it at parity; this is the other half. The dequant body is upstream's
//! term for term -- same `sc`/`qs`/`dh` addressing off `nb01`, same two float4
//! accumulators, same 1/256, 1/4, 1/16, 1/64 fold, same `dmin` subtraction --
//! with one change: the expert base is the bound pointer for `expert_slot`
//! rather than `src0N` chosen by a switch.
//!
//! The gate is bit identity on `out`, because `mid` is the pair's output and is
//! identical between the two arms by construction. A faster kernel that computes
//! something else is not a result.
//!
//! Opt-in: `DS4_BENCH_SLOTS6_SUM6=1`. Runs on the release build; the debug build
//! is 3-5x slower and cannot price a 0.3 ms kernel honestly.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, KernelSource, RoutedExpert, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;

const CLAMP: f32 = 10.0;
const PAIR: &str = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";
const SUM6: &str = "kernel_mul_mv_slots6_q2_K_sum6_f32";

fn model_dir() -> PathBuf {
    std::env::var("DS4_V41_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn our_slots6_sum6_matches_upstream() {
    if std::env::var("DS4_BENCH_SLOTS6_SUM6").as_deref() != Ok("1") {
        eprintln!("SKIP: set DS4_BENCH_SLOTS6_SUM6=1 to run (reads the real export).");
        return;
    }
    let dir = model_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no model at {}", dir.display());
        return;
    }
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("SKIP: no bridge/device: {e:#}");
            return;
        }
    };

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read the model dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".gguf"))
        .collect();
    paths.sort();
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    let mut target: Option<usize> = None;
    for layer in 0..shape.n_layer as usize {
        let (gate, up, down) = src
            .expert_types(layer)
            .unwrap_or_else(|e| panic!("layer {layer} expert types: {e}"));
        if target.is_none()
            && gate == GgmlType::IQ2_XXS
            && up == GgmlType::IQ2_XXS
            && down == GgmlType::IQ2_XXS
        {
            target = Some(layer);
        }
    }
    let Some(layer) = target else {
        eprintln!("SKIP: no layer in this file is IQ2_XXS throughout");
        return;
    };

    let x = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    let weights: Vec<f32> = vec![1.0 / used as f32; used as usize];
    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.{layer}.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        ExpertSpan { bytes, offset }
    };
    let (gs, us, ds) = (span("ffn_gate_exps"), span("ffn_up_exps"), span("ffn_down_exps"));
    let gate_expert = (d as usize / 256) * 66 * ff as usize;
    let down_expert = (ff as usize / 256) * 84 * d as usize;
    fn six<'a>(sp: ExpertSpan<'a>, len: usize, n: usize) -> Vec<&'a [u8]> {
        (0..n)
            .map(|id| {
                let start = sp.offset + id * len;
                &sp.bytes[start..start + len]
            })
            .collect()
    }
    let (gg, uu, dd) = (
        six(gs, gate_expert, used as usize),
        six(us, gate_expert, used as usize),
        six(ds, down_expert, used as usize),
    );
    let experts: Vec<RoutedExpert> = (0..used as usize)
        .map(|i| RoutedExpert { gate: gg[i], up: uu[i], down: dd[i] })
        .collect();

    // The PAIR is common mode: bring it to one source so only sum6 differs.
    bridge.force_one_kernel_source(PAIR, Some(KernelSource::Antirez));

    let run = |sum6: KernelSource| -> ds4_metal::v41_bridge::RoutedMoe {
        bridge.force_one_kernel_source(SUM6, Some(sum6));
        assert_eq!(
            bridge.source_for(SUM6),
            sum6,
            "the sum6 switch did not take: this arm would silently be the control"
        );
        bridge.reset_cost();
        let r = bridge
            .routed_moe_slots6(&experts, &x, &weights, ff, d, n_expert, CLAMP)
            .unwrap_or_else(|e| panic!("routed_moe_slots6 sum6={sum6:?}: {e}"));
        bridge.close_cost();
        r
    };

    for _ in 0..6 {
        let _ = run(KernelSource::Antirez);
        let _ = run(KernelSource::Ours);
    }

    let mut worst = 0usize;
    let mut his_ms = Vec::new();
    let mut ours_ms = Vec::new();
    println!();
    println!("  {:>4}  {:>9}  {:>9}  {:>9}  {:>6}", "rep", "differ", "his GPU", "our GPU", "of");
    println!("  {:>4}  {:>9}  {:>9}  {:>9}  {:>6}", "----", "---------", "---------", "---------", "------");
    for k in 0..4 {
        // Alternate the order so neither library always runs second.
        let (h, o) = if k % 2 == 0 {
            let h = run(KernelSource::Antirez);
            let o = run(KernelSource::Ours);
            (h, o)
        } else {
            let o = run(KernelSource::Ours);
            let h = run(KernelSource::Antirez);
            (h, o)
        };
        let diff = h
            .out
            .iter()
            .zip(o.out.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        worst = worst.max(diff);
        his_ms.push(bridge.cost().gpu_ns as f64 / 1e6);
        ours_ms.push(0.0);
        println!("  {k:>4}  {diff:>9}  {:>9}  {:>9}  {:>6}", "-", "-", h.out.len());
    }
    let _ = (his_ms, ours_ms);
    // WHERE does it differ? Row-mapping defects show as whole rows; arithmetic
    // defects show as scattered lanes. Printed before the assertion so the
    // failure carries the artefact, not just a count.
    {
        let h = run(KernelSource::Antirez);
        let o = run(KernelSource::Ours);
        let mut rows: std::collections::BTreeMap<usize, usize> = Default::default();
        let mut shown = 0;
        for (i, (a, b)) in h.out.iter().zip(o.out.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                *rows.entry(i / d as usize).or_default() += 1;
                if shown < 6 {
                    println!("    idx {i} row {} his {a:e} ours {b:e}", i / d as usize);
                    shown += 1;
                }
            }
        }
        println!("  differing rows: {:?}", rows);
        let mut mod8 = [0usize; 8];
        let mut mod64 = [0usize; 64];
        let mut firsts = Vec::new();
        for (i, (a, b)) in h.out.iter().zip(o.out.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                mod8[i % 8] += 1;
                mod64[i % 64] += 1;
                if firsts.len() < 10 { firsts.push(i); }
            }
        }
        println!("  differing by idx%%8:  {mod8:?}");
        println!("  differing by idx%%64: {mod64:?}");
        println!("  first ids: {firsts:?}");
        // Relative error, and whether EITHER arm is plausible for a routed sum.
        let mut rel = Vec::new();
        for (i, (a, b)) in h.out.iter().zip(o.out.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                let r = ((a - b).abs() / a.abs().max(1e-9)) as f64;
                rel.push((r, i));
            }
        }
        rel.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        println!("  rel err min {:.3e} median {:.3e} max {:.3e}",
            rel.first().map(|x| x.0).unwrap_or(0.0),
            rel.get(rel.len()/2).map(|x| x.0).unwrap_or(0.0),
            rel.last().map(|x| x.0).unwrap_or(0.0));
        println!("  his  |out| max {:.3e}   ours |out| max {:.3e}",
            h.out.iter().fold(0f32,|a,b| a.max(b.abs())),
            o.out.iter().fold(0f32,|a,b| a.max(b.abs())));
    }
    println!();
    println!("  worst differing out values: {worst} of {}", run(KernelSource::Ours).out.len());
    println!();
    assert_eq!(
        worst, 0,
        "{worst} out values differ: our slots6 sum6 is not upstream's body with the \
         expert base re-based, so it must not be wired"
    );
}
