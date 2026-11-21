//! Which half of the served routed MoE owns the 94 GB/s? Price the `slots6`
//! pair and sum6 separately, on the real export, at the served geometry.
//!
//! WHY. Rows 144/156 measured the routed MoE kernels at ~94 GB/s effective
//! against ~297 GB/s for the three dense sites, stable at two expert-cache
//! settings, so the FORMAT is the limit and not the wrapper. Row 161 showed our
//! pair translation is at parity with the reference, and row 163/164 closed the
//! occupancy route in both 16-row shapes. That leaves the dequant arithmetic, and
//! before changing it the deficit has to be localised: the pair reads gate+up
//! (IQ2_XXS, 66 B a block) and the sum6 reads down (Q2_K, 84 B a block). They are
//! different formats and different work per byte, so "94 GB/s" is a blend.
//!
//! HOW. `DS4_V41_DOUBLE_KERNEL` re-issues every dispatch of a named kernel a
//! second time into the same output: the answer cannot change, the work doubles,
//! and the marginal cost is the difference against the control in the same
//! process. Here the pattern is set at RUNTIME (`set_double_pattern`) and the
//! arms are rotated, because this campaign has measured 39% drift inside one
//! 3-run protocol. Non-vacuity is asserted twice: `double_bound()` says the
//! pattern named a registered pipeline, and the dispatch total must rise by one
//! per call. An arm that matches nothing reports a confident zero.
//!
//! `routed_moe_slots6` waits and charges the command buffers, so the GPU column
//! is the device's own time for the pair+sum6 pair of dispatches.
//!
//! Opt-in: `DS4_BENCH_SLOTS6_SPLIT=1`. Reads the export read-only, no model load.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, KernelSource, RoutedExpert, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;

const CLAMP: f32 = 10.0;
const PAIR: &str = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";
const PAIR_NEEDLE: &str = "slots6_iq2_xxs_pair";
const SUM6_NEEDLE: &str = "slots6_q2_K_sum6";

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
fn slots6_kernel_split_is_priced() {
    if std::env::var("DS4_BENCH_SLOTS6_SPLIT").as_deref() != Ok("1") {
        eprintln!("SKIP: set DS4_BENCH_SLOTS6_SPLIT=1 to run (reads the real export).");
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
    assert!(!paths.is_empty(), "no .gguf shards in {}", dir.display());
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
                let start = sp.offset as usize + id * len;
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

    // A POOL of distinct expert sets, because the served path streams different
    // experts every token and this harness would otherwise price a cache-warm
    // read: six experts is ~60 MB, which can sit in this chip's cache between
    // calls. Rotating the set makes each call read bytes the previous call did
    // not touch. `DS4_BENCH_COLD_SETS` sets how many six-expert sets exist.
    let sets: usize = std::env::var("DS4_BENCH_COLD_SETS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    fn one<'a>(sp: ExpertSpan<'a>, base: usize, len: usize, n: usize) -> Vec<&'a [u8]> {
        (0..n)
            .map(|i| {
                let start = sp.offset + (base + i) * len;
                &sp.bytes[start..start + len]
            })
            .collect()
    }
    let mut pool: Vec<Vec<RoutedExpert>> = Vec::new();
    for s in 0..sets {
        let base = s * used as usize;
        if base + used as usize > n_expert as usize {
            break;
        }
        let (a, b, c) = (
            one(gs, base, gate_expert, used as usize),
            one(us, base, gate_expert, used as usize),
            one(ds, base, down_expert, used as usize),
        );
        pool.push(
            (0..used as usize)
                .map(|i| RoutedExpert {
                    gate: a[i],
                    up: b[i],
                    down: c[i],
                })
                .collect(),
        );
    }
    assert!(pool.len() >= 2, "need at least two expert sets for the cold arm");
    let pair_bytes: f64 = (0..used as usize)
        .map(|i| (experts[i].gate.len() + experts[i].up.len()) as f64)
        .sum();
    let sum6_bytes: f64 = (0..used as usize).map(|i| experts[i].down.len() as f64).sum();

    bridge.force_one_kernel_source(PAIR, Some(KernelSource::Ours));
    assert_eq!(bridge.source_for(PAIR), KernelSource::Ours, "the pair swap did not take");

    let run = |pattern: Option<&str>, set: &[RoutedExpert]| -> (f64, u64) {
        bridge.set_double_pattern(pattern.map(|s| s.to_string()));
        bridge.reset_cost();
        let r = bridge
            .routed_moe_slots6(set, &x, &weights, ff, d, n_expert, CLAMP)
            .unwrap_or_else(|e| panic!("routed_moe_slots6 pattern={pattern:?}: {e}"));
        std::hint::black_box(&r);
        bridge.close_cost();
        let gpu = bridge.cost().gpu_ns as f64 / 1e6;
        let disp = bridge.cost().by_site_dispatch.iter().sum();
        (gpu, disp)
    };

    // Warm every arm (a first fetch is not a price), then check non-vacuity.
    for _ in 0..6 {
        let _ = run(None, &experts);
        let _ = run(Some(PAIR_NEEDLE), &experts);
        let _ = run(Some(SUM6_NEEDLE), &experts);
    }
    let (_, base_disp) = run(None, &experts);
    for (arm, needle) in [("pair", PAIR_NEEDLE), ("sum6", SUM6_NEEDLE)] {
        let (_, disp) = run(Some(needle), &experts);
        assert!(bridge.double_bound(), "the {arm} pattern named no registered pipeline");
        assert_eq!(disp, base_disp + 1, "the {arm} arm did not add one dispatch");
    }

    // Rotate control/pair/sum6/sum6/pair/control, so drift cancels in the pair.
    let reps: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let mut gc = Vec::new();
    let mut gp = Vec::new();
    let mut gs6 = Vec::new();
    for _ in 0..reps {
        for arm in [0u8, 1, 2, 2, 1, 0] {
            let (gpu, _) = match arm {
                0 => run(None, &experts),
                1 => run(Some(PAIR_NEEDLE), &experts),
                _ => run(Some(SUM6_NEEDLE), &experts),
            };
            match arm {
                0 => gc.push(gpu),
                1 => gp.push(gpu),
                _ => gs6.push(gpu),
            }
        }
    }
    let (mc, mp, ms) = (
        median(&mut gc),
        median(&mut gp),
        median(&mut gs6),
    );
    let (d_pair, d_sum6) = (mp - mc, ms - mc);
    let gbs = |bytes: f64, ms: f64| bytes / (ms * 1e6);

    println!();
    println!("  layer {layer}, d_embd={d}, n_ff_exp={ff}, six experts");
    println!("  pair reads gate+up {:.2} MB, sum6 reads down {:.2} MB",
        pair_bytes / 1e6, sum6_bytes / 1e6);
    println!();
    println!("  {:>22}  {:>10}  {:>10}  {:>9}", "arm", "GPU ms", "marginal", "GB/s");
    println!("  {:>22}  {:>10}  {:>10}  {:>9}", "----------------------", "----------", "----------", "--------");
    println!("  {:>22}  {mc:>10.4}  {:>10}  {:>9}", "control (pair+sum6)", "-", "-");
    println!("  {:>22}  {mp:>10.4}  {d_pair:>10.4}  {:>9.1}", "pair doubled", gbs(pair_bytes, d_pair));
    println!("  {:>22}  {ms:>10.4}  {d_sum6:>10.4}  {:>9.1}", "sum6 doubled", gbs(sum6_bytes, d_sum6));
    println!();

    // COLD CONTROL: the same call with a DIFFERENT six experts each time. The
    // warm arms above re-read one 60 MB set, which this chip can keep in cache;
    // the served path cannot, because every token routes to different experts.
    for set in pool.iter() {
        let _ = run(None, set);
    }
    let mut cold = Vec::new();
    for r in 0..reps * 2 {
        let set = &pool[r % pool.len()];
        let (gpu, _) = run(None, set);
        cold.push(gpu);
    }
    let mcold = median(&mut cold);
    let all_bytes = pair_bytes + sum6_bytes;
    println!("  {:<22}  {mcold:>10.4}  {:>10}  {:>9.1}",
        "control, set rotated", "-", gbs(all_bytes, mcold));
    println!("  ratio cold/warm {:.3}x on {:.1} MB a call, {} sets cycling",
        mcold / mc, all_bytes / 1e6, pool.len());
    println!();
    println!("  The marginal is the extra dispatch's own time, measured against the");
    println!("  control in the same process. GB/s is decimal, from the bytes read.");
    println!("  Dense sites reach ~297 GB/s; the routed blend is ~94 GB/s.");
    println!();
}