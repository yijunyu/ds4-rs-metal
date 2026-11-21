//! Does widening a `slots6` pair threadgroup buy anything? This is the occupancy
//! lever the handoff identified on 2026-11-20, in BOTH its shapes.
//!
//! WHY THE GEOMETRY MATTERS, and why the old 15 % datum does not answer it. The
//! pair is dispatched `MTLSize::new(32, NSG, 1)`, and a threadgroup covers
//! `NR0 * NSG` output rows. `(NSG=2, NR0=4)` and `(NSG=4, NR0=2)` both cover 8
//! rows, so the earlier NSG=4 trial could not have halved the per-row fixed cost
//! even if its row map had been right — and it was not: the host kept NSG=2, so
//! `sgitg` never left {0,1} and the run computed HALF the rows. The number to
//! price is therefore the product: 16 rows a threadgroup halves the threadgroup
//! count, and the 256-entry codebook load plus the barrier are paid once per
//! threadgroup. Two shapes reach 16 rows and they are not equivalent:
//!
//!   * `(NR0=8, NSG=2)` — same 64 threads, twice the serial chain per simdgroup;
//!   * `(NR0=4, NSG=4)` — 128 threads, the chain unchanged, more warps to hide it.
//!
//! WHY BOTH ARMS COME FROM ONE PROCESS. NR0 and NSG are Metal function constants
//! 601 and 600 in `ds4_kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32`, so the host
//! can build every geometry from the same binary. The arms are rotated
//! A/B/C/C/B/A; this campaign has measured 39 % drift inside one 3-run protocol,
//! so two separate rounds are not evidence.
//!
//! WHY THE REFERENCE CANNOT BE THE CONTROL. His slots6 pair bakes
//! `N_R0_IQ2_XXS = 4` in its source; `args.nr0` does not move `first_row` there.
//! So the arms force OUR pair, assert `source_for` reports `Ours` (a silent
//! fallback would be control against control, the failure rows 142-158 kept
//! hitting) and the setter refuses a non-4 NR0 on his kernel at the dispatch site.
//!
//! WHAT THIS PRICES. The whole `routed_moe_slots6` call: our pair at 4 or 8 rows a
//! simdgroup, plus the reference sum6 fixed at its own 4. The sum6 is common mode,
//! so the delta is the pair's geometry. Bit identity is asserted on `mid` and
//! `out` before any timing is read.
//!
//! Opt-in: `DS4_BENCH_SLOTS6_OCC=1`. Reads the export read-only, no model load.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, KernelSource, RoutedExpert, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;
use std::time::Instant;

const CLAMP: f32 = 10.0;
const PAIR: &str = "kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32";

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
fn slots6_pair_occupancy_is_priced() {
    if std::env::var("DS4_BENCH_SLOTS6_OCC").as_deref() != Ok("1") {
        eprintln!("SKIP: set DS4_BENCH_SLOTS6_OCC=1 to run (reads the real export).");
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

    // The same layer choice as the served-MoE timing bench: the export is a
    // mixed-type file, so scan for the first IQ2_XXS-throughout layer rather than
    // assuming layer 0.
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
    // Six real expert blocks. Any six price the same kernels; fixed ids keep the
    // router, whose dtype this file stores as BF16, out of the measurement.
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

    // The arms are ours at two geometries; assert the switch took, because his
    // kernel cannot express 8 and a silent fall-back would be control/control.
    bridge.force_one_kernel_source(PAIR, Some(KernelSource::Ours));
    assert_eq!(
        bridge.source_for(PAIR),
        KernelSource::Ours,
        "the switch did not take: the pair would silently run his 4-row kernel"
    );

    let run = |nr0: u32, nsg: u32| -> (f64, f64, ds4_metal::v41_bridge::RoutedMoe) {
        bridge.set_slots6_pair_nr0(nr0);
        bridge.set_slots6_pair_nsg(nsg);
        bridge.reset_cost();
        let t0 = Instant::now();
        let r = bridge
            .routed_moe_slots6(&experts, &x, &weights, ff, d, n_expert, CLAMP)
            .unwrap_or_else(|e| panic!("routed_moe_slots6 at nr0={nr0} nsg={nsg}: {e}"));
        let wall = t0.elapsed().as_secs_f64() * 1e3;
        bridge.close_cost();
        let gpu = bridge.cost().gpu_ns as f64 / 1e6;
        (wall, gpu, r)
    };

    // Three geometries, all 4 rows a simdgroup except the last: the control is
    // 8 rows a threadgroup, the WIDE arm doubles the threads (16 rows, chain
    // unchanged), the LONG arm doubles the chain (16 rows, threads unchanged).
    // Warm both pipelines, then check geometry changes no bit before pricing.
    for _ in 0..8 {
        let _ = run(4, 2);
        let _ = run(4, 4);
        let _ = run(8, 2);
    }
    let (_, _, a) = run(4, 2);
    let (_, _, b) = run(4, 4);
    let (_, _, c) = run(8, 2);
    let diff = |u: &[f32], v: &[f32]| -> usize {
        u.iter()
            .zip(v.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let (dmid_b, dout_b) = (diff(&a.mid, &b.mid), diff(&a.out, &b.out));
    let (dmid_c, dout_c) = (diff(&a.mid, &c.mid), diff(&a.out, &c.out));
    println!();
    println!("  bytes read a layer: {} MB (gate+up+down, six experts)",
        (3 * used as usize * ((d as usize / 256) * 66 * ff as usize
            + (ff as usize / 256) * 84 * d as usize)) as f64 / 1e6);
    println!("  (4,4) vs control: {dmid_b} of {} mid differ, {dout_b} of {} out differ",
        a.mid.len(), a.out.len());
    println!("  (8,2) vs control: {dmid_c} of {} mid differ, {dout_c} of {} out differ",
        a.mid.len(), a.out.len());
    assert_eq!((dmid_b, dout_b), (0, 0), "NSG=4 changed the activations");
    assert_eq!((dmid_c, dout_c), (0, 0), "NR0=8 changed the activations");

    // Interleaved rotation A/B/C/C/B/A per round, so drift cancels in the pair.
    let reps: usize = std::env::var("DS4_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let mut wa = Vec::new();
    let mut wb = Vec::new();
    let mut wc = Vec::new();
    let mut ga = Vec::new();
    let mut gb = Vec::new();
    let mut gc = Vec::new();
    for _ in 0..reps {
        // 0 = control, 1 = wide, 2 = long. Twice each, mirrored.
        for (nr0, nsg, arm) in [
            (4u32, 2u32, 0usize),
            (4, 4, 1),
            (8, 2, 2),
            (8, 2, 2),
            (4, 4, 1),
            (4, 2, 0),
        ] {
            let (wv, gv, _) = run(nr0, nsg);
            match arm {
                0 => {
                    wa.push(wv);
                    ga.push(gv);
                }
                1 => {
                    wb.push(wv);
                    gb.push(gv);
                }
                _ => {
                    wc.push(wv);
                    gc.push(gv);
                }
            }
        }
    }
    let (ma, mb, mc, pa, pb, pc) = (
        median(&mut wa),
        median(&mut wb),
        median(&mut wc),
        median(&mut ga),
        median(&mut gb),
        median(&mut gc),
    );
    println!();
    println!("  {:>8}  {:>10}  {:>10}  {:>9}", "NR0,NSG", "wall ms", "GPU ms", "ratio");
    println!("  {:>8}  {:>10}  {:>10}  {:>9}", "-------", "----------", "----------", "--------");
    println!("  {:>8}  {ma:>10.4}  {pa:>10.4}  {:>9}", "4,2", "control");
    println!("  {:>8}  {mb:>10.4}  {pb:>10.4}  {:>8.3}x", "4,4", mb / ma);
    println!("  {:>8}  {mc:>10.4}  {pc:>10.4}  {:>8.3}x", "8,2", mc / ma);
    println!();
    println!("  GPU ratio (4,4) {:.3}x, (8,2) {:.3}x; wall {:.3}x and {:.3}x",
        pb / pa, pc / pa, mb / ma, mc / ma);
    println!("  Both arms are OUR pair with the reference sum6; the sum6 is common");
    println!("  mode, so the deltas are the pair's rows-per-threadgroup shape.");
    println!();
}