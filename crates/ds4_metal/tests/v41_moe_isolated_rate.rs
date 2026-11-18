//! Is routed_moe slow because of its FORMAT, or because of what the served walk
//! does around it?
//!
//! Row 143 fit GPU time per dispatch across the sites that carry weights:
//!
//!     t_us = 11.8 + 3.37 * MB/disp        (three non-MoE sites, ±0.7 us)
//!
//! That is ~297 GB/s of streaming plus a fixed cost, and it describes
//! `attn_out_chain`, `attn_project` and `hc_mix_norm` almost exactly. `routed_moe`
//! sits **+44 us/dispatch above it** -- 19.5 ms of its 31.7 ms, and of the 77 ms
//! GPU total. The fit cannot say whether that excess belongs to the IQ2_XXS/Q2_K
//! dequant arithmetic, to the mmap window bindings under it, or to the 9 extra
//! dispatches the site is charged that are not MoE at all (440 a step against the
//! encoder's own 2 a layer = 80).
//!
//! This probe removes the last of those three by measuring the MoE kernels ALONE:
//! one `routed_moe_ids` call per layer's worth of experts, no step around it, no
//! tail, no slab bookkeeping. If the isolated rate lands near 297 GB/s the excess
//! is the WRAPPER; if it lands near 65 the excess is the FORMAT.
//!
//! **GPU time, not wall.** `GPUEndTime - GPUStartTime` is reported by the device
//! and stayed within 0.1 ms across three runs of the served probe on a host whose
//! step time moved 4x. The bytes are counted from the slices this probe hands in,
//! so the rate cannot be inflated by charging the site's non-MoE dispatches.
//!
//! Opt-in: DS4_BENCH_MOE_RATE=1. Reads the real export read-only.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;

const CLAMP: f32 = 10.0;

fn model_dir() -> PathBuf {
    std::env::var("DS4_V41_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/coder/IQ2_XXS"))
}

#[test]
fn the_isolated_routed_moe_rate_decides_whether_the_excess_is_format_or_wrapper() {
    if std::env::var("DS4_BENCH_MOE_RATE").as_deref() != Ok("1") {
        eprintln!("SKIP: set DS4_BENCH_MOE_RATE=1 to run (reads the real export).");
        return;
    }
    let dir = model_dir();
    if !dir.is_dir() {
        eprintln!("SKIP: no model at {}", dir.display());
        return;
    }
    let Ok(bridge) = V41Bridge::open() else {
        eprintln!("SKIP: no bridge/device.");
        return;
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
    let shape = V41Shape::from_gguf(src.meta()).expect("shape");
    let (d, ff, n_expert, used) = (
        shape.d_embd,
        shape.n_ff_exp,
        shape.n_expert,
        shape.n_expert_used,
    );
    // The LAYER and the FORMAT are read from the file, not assumed. This export
    // is mixed-type -- the first version of this probe hardcoded IQ2_XXS/Q2_K and
    // layer 0, and the gate tensor then needed 583,925,760 B out of a 495,452,160
    // B mapping, because layer 0's gate is not IQ2_XXS. Pick the first layer
    // whose three expert tensors all use the arm this probe knows how to drive,
    // and refuse rather than fall back to a guessed format.
    let mut layer: Option<u32> = None;
    for l in 0..shape.n_layer as usize {
        let (gt, ut, dt) = src.expert_types(l).expect("expert types");
        // Any recipe the encoder has an arm for, preferring the plain IQ2_XXS
        // triple. This export carries IQ1_M / IQ2_XXS / IQ2_XS and NO Q2_K, so
        // targeting Q2_K -- which is the 0731 recipe and what `Default` returns
        // -- silently skipped every layer.
        let supported = |t: GgmlType| {
            matches!(t, GgmlType::IQ1_M | GgmlType::IQ2_XS | GgmlType::IQ2_XXS)
        };
        if gt == GgmlType::IQ2_XXS && ut == GgmlType::IQ2_XXS && supported(dt) {
            layer = Some(l as u32);
            break;
        }
    }
    let Some(LAYER) = layer else {
        let mut mix: Vec<(String, String, String)> = Vec::new();
        for l in 0..shape.n_layer as usize {
            let (gt, ut, dt) = src.expert_types(l).expect("expert types");
            let t = (format!("{gt:?}"), format!("{ut:?}"), format!("{dt:?}"));
            if !mix.contains(&t) {
                mix.push(t);
            }
        }
        eprintln!("SKIP: no IQ2_XXS/Q2_K layer. Expert recipes present (gate, up, down): {mix:?}");
        return;
    };
    let (gt, ut, dt) = src.expert_types(LAYER as usize).expect("expert types");
    let quant = MoeExpertQuant { gate_up: gt, down: dt };
    eprintln!("using layer {LAYER}: gate/up {gt:?}, down {dt:?}");

    // The layer's expert tensors, exactly as the served walk binds them.
    // `src.span` resolves a name to the SHARD that holds it -- the split export
    // puts layer 0's experts in a shard that is not the config one, so reading
    // `paths[0]` for them finds nothing (this probe's first version did exactly
    // that and failed with "the file has no blk.0.ffn_gate_exps.weight").
    let gate_sp = src.span(&format!("blk.{LAYER}.ffn_gate_exps.weight")).expect("gate_exps");
    let up_sp = src.span(&format!("blk.{LAYER}.ffn_up_exps.weight")).expect("up_exps");
    let down_sp = src.span(&format!("blk.{LAYER}.ffn_down_exps.weight")).expect("down_exps");
    let gate_b = gate_sp.bytes;
    let up_b = up_sp.bytes;
    let down_b = down_sp.bytes;
    let gate_expert_bytes = gate_b.len() as u64 / n_expert as u64;
    let down_expert_bytes = down_b.len() as u64 / n_expert as u64;

    let gate = ExpertSpan { bytes: gate_b, offset: 0 };
    let up = ExpertSpan { bytes: up_b, offset: 0 };
    let down = ExpertSpan { bytes: down_b, offset: 0 };

    let selected: Vec<i32> = (0..used as i32).collect();
    let x = vec![0.01f32; d as usize];
    let weights = vec![1.0f32 / used as f32; used as usize];

    // Bytes one CALL makes the GPU read: six experts, gate+up (mid_dim rows of
    // `d`) and down (d rows of `mid_dim`). Counted from the slices, not assumed.
    let mid_dim = ff;
    let out_dim = d;
    let _ = (mid_dim, out_dim);
    let call_bytes = used as u64 * (2 * gate_expert_bytes + down_expert_bytes);

    // Warm: first call allocates pools, compiles any lazily-built pipeline.
    let _ = bridge
        .routed_moe_ids(quant, gate, up, down, &selected, LAYER, &x, &weights, mid_dim, out_dim, n_expert, CLAMP, None)
        .expect("warm routed_moe_ids");

    let reps = 40u32; // one token's worth of layers, so the figure is comparable
    let mut gpu_ms: Vec<f64> = Vec::new();
    let mut wall_ms: Vec<f64> = Vec::new();
    for _ in 0..5 {
        bridge.reset_cost();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            bridge
                .routed_moe_ids(
                    quant, gate, up, down, &selected, LAYER, &x, &weights, mid_dim, out_dim,
                    n_expert, CLAMP, None,
                )
                .expect("routed_moe_ids");
        }
        wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let c = bridge.cost();
        gpu_ms.push(c.gpu_ns as f64 / 1e6);
    }
    gpu_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    wall_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let g_med = gpu_ms[gpu_ms.len() / 2];
    let w_med = wall_ms[wall_ms.len() / 2];
    let total_bytes = call_bytes * reps as u64;

    // The per-dispatch figures row 143's fit is stated in.
    let disp = (reps * 2) as f64; // pair + sum6 per call
    let mb_per_disp = total_bytes as f64 / 1e6 / disp;
    let us_per_disp = g_med * 1e3 / disp;

    println!();
    println!("  The routed MoE kernels ALONE, {reps} calls, real IQ2_XXS/Q2_K layer {LAYER}");
    println!("    one call reads           {:.2} MB (6 experts, gate+up+down)", call_bytes as f64 / 1e6);
    println!("    GPU busy (median of 5)   {g_med:.2} ms   wall {w_med:.1} ms");
    println!("    streamed                 {:.2} GB in {g_med:.2} ms = {:.0} GB/s",
             total_bytes as f64 / 1e9, total_bytes as f64 / g_med / 1e6);
    println!();
    println!("    per dispatch: {mb_per_disp:.2} MB, {us_per_disp:.1} us");
    println!("    row 143's line for the other three sites:");
    println!("      11.8 us + 3.37 x MB/disp = {:.1} us predicted", 11.8 + 3.37 * mb_per_disp);
    println!("    this probe measures    {us_per_disp:.1} us");
    println!();
    let excess = us_per_disp - (11.8 + 3.37 * mb_per_disp);
    println!("    EXCESS vs the line: {excess:+.1} us/dispatch");
    println!();
    println!("    If this excess matches the served site's +44 us, the cost is the");
    println!("    FORMAT and the wrapper is innocent. If it vanishes here, the served");
    println!("    walk is adding it around the kernels.");
    println!();

    // THE SEPARATION ROW 144 ASKED FOR, AND THE REASON IT CANNOT BE MADE THIS WAY.
    //
    // Row 144 left "dequant arithmetic vs mmap window bindings" open, and the
    // obvious experiment is an A/B: bind the same expert bytes through
    // `weight_buffer`'s NO-COPY window (mapping registered) against its COPY
    // path (unregistered), same kernels, same bytes. Run that and both arms
    // upload the identical 2,190 MB -- because `encode_routed_moe_n` NEVER
    // CALLS `weight_buffer`: it has zero occurrences of it, and copies the six
    // experts into a slab instead. So for the routed MoE there is no window to
    // eliminate, and the A/B measures two copies.
    //
    // `bytes_up` is what proves that rather than leaving it as a guess: it is
    // charged by the slab copy and by `counted_buffer_with_data`, and nothing
    // in the routed path can avoid it. The assert below is what stops this
    // probe from ever again reporting "no difference" between two arms that
    // were the same arm.
    bridge.reset_cost();
    for _ in 0..1 {
        bridge
            .routed_moe_ids(quant, gate, up, down, &selected, LAYER, &x, &weights,
                            mid_dim, out_dim, n_expert, CLAMP, None)
            .expect("routed_moe_ids");
    }
    let one_call_up = bridge.cost().bytes_up;
    eprintln!();
    eprintln!("  one call uploads {:.2} MB through the slab path (no window is ever built:",
              one_call_up as f64 / 1e6);
    eprintln!("  encode_routed_moe_n has zero calls to `weight_buffer`), so the copy-vs-window");
    eprintln!("  A/B has no window arm to run and is NOT reported as a result.");
    eprintln!();
    assert!(
        one_call_up > 0,
        "the routed MoE uploaded nothing, so `bytes_up` is not observing its binding and the \
         slab-vs-window question has to be re-opened from scratch"
    );

    // WHAT THIS ASSERTS. Not a rate in either direction -- the question is the
    // direction. What it requires is that the measurement is non-vacuous: the
    // kernels ran, read the bytes they claim, and the GPU reported a timed
    // window. A zero-byte or zero-GPU run would make every ratio above a
    // division of dust.
    assert!(total_bytes > 0, "the probe handed in no expert bytes");
    assert!(g_med > 0.0, "the GPU reported no busy window, so there is no rate");
    assert!(
        g_med < w_med,
        "GPU busy {g_med:.2} ms is not less than wall {w_med:.1} ms, which cannot be true for a \
         measured window -- the counters disagree"
    );
}
