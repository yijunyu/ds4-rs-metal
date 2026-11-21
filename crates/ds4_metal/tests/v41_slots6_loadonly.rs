//! Price the slots6 IQ2_XXS pair's LOAD PATH against its full time.
//!
//! WHY. The Q5_K fast kernel was split this way once: a load-only ablation put
//! its dequant arithmetic at ~60% of the kernel and its load path near 255 GB/s
//! (history round: diagnosis). The 2-bit routed pair has never been split, so
//! `routed` arithmetic edits are unpriced -- rows 163/164 closed the geometry
//! lever and row 165 showed both routed halves at ~127 GB/s, but not how much of
//! that time is bytes and how much is dequant.
//!
//! HOW. Function constant 602 in OUR slots6 pair makes the kernel read every
//! global byte the full kernel reads (the row's qg/qu words, both half scales,
//! the y slice) and skip the codebook gathers, sign selects and float4 dots. It
//! writes garbage by design. The reference's pair declares no 602, so the arms
//! force OUR kernel and assert the swap took.
//!
//! The pair is priced by doubling it (`DS4_V41_DOUBLE_KERNEL` set at runtime):
//!
//!   pair_full = (control with pair doubled) - (control)
//!   pair_load = (load-only with pair doubled) - (load-only)
//!
//! Arms are rotated A/B/C/D/D/C/B/A inside one process, because this campaign
//! has measured 39% drift inside one 3-run protocol and a ~4.2% noise floor
//! between adjacent arms.
//!
//! PREDICTION (written before the measurement, 2026-11-21, round 1):
//! `pair_load / pair_full <= 0.55` -- the dequant arithmetic is the majority of
//! the routed pair's device time, transferring the Q5_K finding to IQ2_XXS.
//! The KPI C is expected UNCHANGED: this is a diagnostic, not an edit.
//!
//! Opt-in: `DS4_BENCH_SLOTS6_LOADONLY=1`. Reads the export read-only.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, KernelSource, RoutedExpert, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;

const CLAMP: f32 = 10.0;
const PAIR: &str = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";
// The doubling pattern is matched against the PIPELINE CACHE KEY, and the two
// arms are two different specialisations of the same kernel (`_b602=0` and
// `_b602=1`). A needle on the KERNEL name alone binds to whichever slot was
// registered first, so the load-only arm silently ran undoubled and its
// marginal cost measured ~0. Key on the constant instead.
const PAIR_NEEDLE_OFF: &str = "b602=0";
const PAIR_NEEDLE_ON: &str = "b602=1";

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

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn slots6_pair_loadonly_is_priced() {
    if std::env::var("DS4_BENCH_SLOTS6_LOADONLY").as_deref() != Ok("1") {
        eprintln!("SKIP: set DS4_BENCH_SLOTS6_LOADONLY=1 to run (reads the real export).");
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
    assert_eq!(used, 6, "the slots6 kernels take six experts");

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
    assert_eq!(x.len(), d as usize, "the checked-in activation is the wrong width");
    let weights: Vec<f32> = vec![1.0 / used as f32; used as usize];

    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.{layer}.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        ExpertSpan { bytes, offset }
    };
    let (gs, us, ds) = (
        span("ffn_gate_exps"),
        span("ffn_up_exps"),
        span("ffn_down_exps"),
    );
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
        .map(|i| RoutedExpert {
            gate: gg[i],
            up: uu[i],
            down: dd[i],
        })
        .collect();
    let pair_bytes: f64 = (0..used as usize)
        .map(|i| (experts[i].gate.len() + experts[i].up.len()) as f64)
        .sum();

    bridge.force_one_kernel_source(PAIR, Some(KernelSource::Ours));
    assert_eq!(bridge.source_for(PAIR), KernelSource::Ours, "the pair swap did not take");

    let run = |loadonly: bool, double: bool| -> (f64, u64) {
        bridge.set_slots6_pair_loadonly(loadonly);
        let needle = if loadonly { PAIR_NEEDLE_ON } else { PAIR_NEEDLE_OFF };
        bridge.set_double_pattern(if double { Some(needle.to_string()) } else { None });
        bridge.reset_cost();
        let r = bridge
            .routed_moe_slots6(&experts, &x, &weights, ff, d, n_expert, CLAMP)
            .unwrap_or_else(|e| panic!("routed_moe_slots6 loadonly={loadonly} double={double}: {e}"));
        std::hint::black_box(&r);
        bridge.close_cost();
        let gpu = bridge.cost().gpu_ns as f64 / 1e6;
        let disp = bridge.cost().by_site_dispatch.iter().sum();
        (gpu, disp)
    };

    for _ in 0..6 {
        let _ = run(false, false);
        let _ = run(false, true);
        let _ = run(true, false);
        let _ = run(true, true);
    }
    // Non-vacuity: EACH arm's doubling pattern must bind its own pipeline and add
    // exactly one dispatch. The first run of this test checked only the full
    // arm; the load-only arm resolved to the full pipeline's slot, never doubled,
    // and reported a marginal of ~0 as if the arithmetic were the entire kernel.
    for loadonly in [false, true] {
        let (_, base) = run(loadonly, false);
        let (_, doubled) = run(loadonly, true);
        assert!(
            bridge.double_bound(),
            "loadonly={loadonly}: the pattern named no registered pipeline"
        );
        assert_eq!(
            doubled,
            base + 1,
            "loadonly={loadonly}: the doubling arm did not add one dispatch"
        );
    }

    let reps: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut c = Vec::new();
    let mut e = Vec::new();
    for _ in 0..reps {
        for arm in [0u8, 1, 2, 3, 3, 2, 1, 0] {
            let (gpu, _) = match arm {
                0 => run(false, false),
                1 => run(false, true),
                2 => run(true, false),
                _ => run(true, true),
            };
            match arm {
                0 => a.push(gpu),
                1 => b.push(gpu),
                2 => c.push(gpu),
                _ => e.push(gpu),
            }
        }
    }
    let (ma, mb, mc, me) = (
        median(&mut a),
        median(&mut b),
        median(&mut c),
        median(&mut e),
    );
    let full = mb - ma;
    let load = me - mc;
    let ratio = load / full;

    println!();
    println!("  layer {layer}, pair reads {:.2} MB (gate+up, six experts)", pair_bytes / 1e6);
    println!();
    println!("  {:>26}  {:>10}", "arm", "GPU ms");
    println!("  {:>26}  {:>10}", "--------------------------", "----------");
    println!("  {:>26}  {ma:>10.4}", "control");
    println!("  {:>26}  {mb:>10.4}", "control + pair doubled");
    println!("  {:>26}  {mc:>10.4}", "load-only");
    println!("  {:>26}  {me:>10.4}", "load-only + pair doubled");
    println!();
    println!("  pair full      {full:.4} ms  ({:.1} GB/s)", pair_bytes / (full * 1e6));
    println!("  pair load-only {load:.4} ms  ({:.1} GB/s)", pair_bytes / (load * 1e6));
    println!("  ratio load/full {ratio:.3}  (prediction: <= 0.55)");
    println!("  arithmetic share {:.1}%", (1.0 - ratio) * 100.0);
    println!(
        "  PREDICTION {}",
        if ratio <= 0.55 { "REALISED" } else { "UNREALISED (record the wrong cause)" }
    );
    println!();

    // The prediction is CHECKED, not enforced: an unrealised prediction is a wrong
    // cause and belongs in the memory, not in a failing build. Only the sanity
    // bounds are asserted -- a ratio outside (0, 2] means the instrument, not the
    // kernel, is being read.
    assert!(
        ratio > 0.02 && ratio <= 2.0,
        "the load-only arm measured {ratio:.3} of the full pair; that is an \
         instrument defect, not a result"
    );}
