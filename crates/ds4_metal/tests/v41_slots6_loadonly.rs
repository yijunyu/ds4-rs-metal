//! Split the slots6 IQ2_XXS pair's 53% arithmetic into DOT work and GATHER+SELECT work.
//!
//! ROUND 1 (row 166) priced the pair's load path: full 0.2922 ms, load-only
//! 0.1373 ms, arithmetic share 53.0%. That says arithmetic is the lever but not
//! WHICH arithmetic. This adds a second diagnostic mode:
//!
//!   full      (602=0, 603=0)  the served kernel
//!   no-dot    (602=0, 603=1)  gathers and sign selects still run and every lane
//!                             is consumed with adds; the four float4 dots are
//!                             replaced by adds
//!   load-only (602=1, 603=0)  every global byte read, no gathers/selects/dots
//!
//! Each mode is priced by doubling it, with the needle on the FUNCTION-CONSTANT
//! key: a kernel-name needle binds whichever specialisation registered first and
//! silently runs the arm undoubled (that is how round 1's first run reported a
//! zero marginal). Non-vacuity is asserted per mode.
//!
//! PREDICTION (written before the measurement, 2026-11-21, round 2):
//! **no-dot <= 0.21 ms**, i.e. the dots are at least 55% of the pair's arithmetic
//! (>= 0.085 of the 0.155 ms), and the codebook gathers plus sign selects are the
//! minority. The Q5_K family's load-only split did not separate the two, so this
//! transfers no number -- it tests whether the dequant MULTIPLIES are the cost.
//! C is expected unchanged: both diagnostic modes smoke garbage and are never
//! served.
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

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Full,
    NoDot,
    LoadOnly,
}

impl Mode {
    fn flags(self) -> (bool, bool) {
        match self {
            Mode::Full => (false, false),
            Mode::NoDot => (false, true),
            Mode::LoadOnly => (true, false),
        }
    }
    // The pipeline cache key appends `_b602=<loadonly>_b603=<nodot>`.
    fn needle(self) -> &'static str {
        match self {
            Mode::Full => "b602=0_b603=0",
            Mode::NoDot => "b602=0_b603=1",
            Mode::LoadOnly => "b602=1_b603=0",
        }
    }
    fn name(self) -> &'static str {
        match self {
            Mode::Full => "full",
            Mode::NoDot => "no-dot",
            Mode::LoadOnly => "load-only",
        }
    }
}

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
fn slots6_pair_arithmetic_is_split() {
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

    let run = |mode: Mode, double: bool| -> (f64, u64) {
        let (loadonly, nodot) = mode.flags();
        bridge.set_slots6_pair_loadonly(loadonly);
        bridge.set_slots6_pair_nodot(nodot);
        bridge.set_double_pattern(if double { Some(mode.needle().to_string()) } else { None });
        bridge.reset_cost();
        let r = bridge
            .routed_moe_slots6(&experts, &x, &weights, ff, d, n_expert, CLAMP)
            .unwrap_or_else(|e| panic!("routed_moe_slots6 mode={}: {e}", mode.name()));
        std::hint::black_box(&r);
        bridge.close_cost();
        let gpu = bridge.cost().gpu_ns as f64 / 1e6;
        let disp = bridge.cost().by_site_dispatch.iter().sum();
        (gpu, disp)
    };

    for _ in 0..6 {
        for m in [Mode::Full, Mode::NoDot, Mode::LoadOnly] {
            let _ = run(m, false);
            let _ = run(m, true);
        }
    }
    // Non-vacuity per mode: the pattern must bind ITS pipeline and add one dispatch.
    for m in [Mode::Full, Mode::NoDot, Mode::LoadOnly] {
        let (_, base) = run(m, false);
        let (_, doubled) = run(m, true);
        assert!(bridge.double_bound(), "{}: the pattern named no registered pipeline", m.name());
        assert_eq!(doubled, base + 1, "{}: the doubling arm did not add a dispatch", m.name());
    }

    let reps: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let mut full = (Vec::new(), Vec::new());
    let mut nod = (Vec::new(), Vec::new());
    let mut load = (Vec::new(), Vec::new());
    for _ in 0..reps {
        // Mirrored rotation so drift cancels in every marginal.
        for (m, double) in [
            (Mode::Full, false),
            (Mode::Full, true),
            (Mode::NoDot, false),
            (Mode::NoDot, true),
            (Mode::LoadOnly, false),
            (Mode::LoadOnly, true),
            (Mode::LoadOnly, true),
            (Mode::LoadOnly, false),
            (Mode::NoDot, true),
            (Mode::NoDot, false),
            (Mode::Full, true),
            (Mode::Full, false),
        ] {
            let (gpu, _) = run(m, double);
            let bag = match m {
                Mode::Full => &mut full,
                Mode::NoDot => &mut nod,
                Mode::LoadOnly => &mut load,
            };
            if double {
                bag.1.push(gpu);
            } else {
                bag.0.push(gpu);
            }
        }
    }
    let marg = |(base, doubled): (&mut Vec<f64>, &mut Vec<f64>)| -> (f64, f64) {
        let b = median(base);
        let d = median(doubled);
        (b, d - b)
    };
    let (bf, pair_full) = marg((&mut full.0, &mut full.1));
    let (bn, pair_nodot) = marg((&mut nod.0, &mut nod.1));
    let (bl, pair_load) = marg((&mut load.0, &mut load.1));

    println!();
    println!("  layer {layer}, pair reads {:.2} MB (gate+up, six experts)", pair_bytes / 1e6);
    println!();
    println!("  {:>10}  {:>10}  {:>10}  {:>9}", "mode", "base ms", "pair ms", "GB/s");
    println!("  {:>10}  {:>10}  {:>10}  {:>9}", "----------", "----------", "----------", "--------");
    for (n, b, p) in [
        ("full", bf, pair_full),
        ("no-dot", bn, pair_nodot),
        ("load-only", bl, pair_load),
    ] {
        println!("  {n:>10}  {b:>10.4}  {p:>10.4}  {:>9.1}", pair_bytes / (p * 1e6));
    }
    let arith = pair_full - pair_load;
    let dots = pair_full - pair_nodot;
    let gs_work = pair_nodot - pair_load;
    println!();
    println!(
        "  arithmetic {:.4} ms = dots {:.4} ({:.1}%) + gather/select {:.4} ({:.1}%)",
        arith,
        dots,
        100.0 * dots / arith,
        gs_work,
        100.0 * gs_work / arith
    );
    println!(
        "  PREDICTION no-dot <= 0.21 ms: {}  (measured {:.4})",
        if pair_nodot <= 0.21 { "REALISED" } else { "UNREALISED (record the wrong cause)" },
        pair_nodot
    );
    println!();

    // Sanity bounds only: the prediction is checked and recorded, not enforced.
    assert!(
        pair_load > 0.0 && pair_nodot >= pair_load && pair_full >= pair_nodot,
        "the three modes are not ordered load-only <= no-dot <= full: \
         {pair_load:.4} / {pair_nodot:.4} / {pair_full:.4}"
    );
}
