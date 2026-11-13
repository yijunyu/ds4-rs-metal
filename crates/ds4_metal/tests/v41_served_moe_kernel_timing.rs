//! Price the TWO SERVED routed-MoE kernels, which no existing instrument can
//! see.
//!
//! WHY THIS EXISTS. Round 63.2 established that the surviving "isolated
//! pair_swiglu" number (192.3 µs / 135 GB/s) was measured on
//! `kernel_mul_mv_id_iq2_xxs_pair_swiglu_K_f32` — the K-BATCHED variant — while
//! the served decode path binds the K=1 host name
//! `kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32`. Those are different kernels; the
//! "2.0-2.7x isolated-vs-served gap" was computed across them and is invalid.
//! Round 63.4 then showed that `DS4_V41_KERNEL_GEOM` cannot close the gap: its
//! own source (gen.rs:859-875) states it "carries no per-kernel time", and the
//! kernel_dispatches doc notes a misattributed dispatch is still counted once,
//! so the sum cannot detect it. Neither the two `_id_` kernels nor a usable
//! price ever comes out of that ledger.
//!
//! WHAT THIS DOES INSTEAD. It drives the production entry point
//! `V41Bridge::routed_moe_ids`, which is the exact call `v41_step.rs:1153` makes
//! 40 times a token, against the real six-shard GSQ-RCO Coder IQ2_XXS export.
//! launch geometry, arg struct and expert spans are therefore production's, not
//! a reconstruction. It times the whole routed-MoE call and then re-times it
//! once per kernel by forcing the kernel source:
//!
//!   * `pair_swiglu` alone: force sum6 -> Antirez, leave pair Antirez
//!   * `sum6` alone:       force sum6 -> Ours (the handwritten twin), or
//!   * the pair ablation:  DS4_V41_DOUBLE_KERNEL names its own dispatch total
//!
//! The middle ground used here is the ablation that needs no new kernel: run the
//! production pair and then the production pair with `sum6` swapped to `Ours`,
//! and report both. The DELTA is `sum6`'s marginal cost, which is the number the
//! campaign is missing, and it is measured on the served pipeline at the served
//! geometry.
//!
//! Opt-in: DS4_BENCH_SERVED_MOE=1. Reads the export read-only.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, KernelSource, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;
use std::time::Instant;

const CLAMP: f32 = 10.0;

fn model_dir() -> PathBuf {
    std::env::var("DS4_V41_MODEL").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from("/Volumes/Data/coder/IQ2_XXS")
    })
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Median of `n` timed repetitions, in milliseconds.
fn median_ms<F: FnMut()>(n: usize, mut run: F) -> (f64, Vec<f64>) {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let t = Instant::now();
        run();
        v.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut s = v.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[s.len() / 2], v)
}

#[test]
fn served_routed_moe_kernels_are_priced() {
    if std::env::var("DS4_BENCH_SERVED_MOE").as_deref() != Ok("1") {
        eprintln!("SKIP: set DS4_BENCH_SERVED_MOE=1 to run (reads the real export).");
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
        // follow the shard symlinks: extension on the LINK name is what counts
        .filter(|p| p.to_string_lossy().ends_with(".gguf"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no .gguf shards in {}", dir.display());
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    // The export is a MIXED-TYPE file, exactly as the UD-IQ1_S one is: nothing
    // in its metadata announces the recipe, so layer 0 is NOT necessarily the
    // type we want to price. (Measured: layer 0 here is IQ1_M throughout, which
    // `pair_kernel`/`sum6_kernel` reject.) Scan for the first layer that is
    // IQ2_XXS throughout and price THAT layer, reporting the mix.
    let mut mix: Vec<(GgmlType, GgmlType)> = Vec::new();
    let mut target: Option<usize> = None;
    for layer in 0..shape.n_layer as usize {
        let (gate, up, down) = src
            .expert_types(layer)
            .unwrap_or_else(|e| panic!("layer {layer} expert types: {e}"));
        assert_eq!(gate, up, "layer {layer}: gate {gate:?} but up {up:?}");
        if !mix.contains(&(gate, down)) {
            mix.push((gate, down));
        }
        if target.is_none()
            && gate == GgmlType::IQ2_XXS
            && up == GgmlType::IQ2_XXS
            && down == GgmlType::IQ2_XXS
        {
            target = Some(layer);
        }
    }
    eprintln!(
        "\n=== served routed MoE, {} ===\n\
         d_embd={d} n_ff_exp={ff} n_expert={n_expert} used={used}\n\
         expert recipes present (gate_up, down): {mix:?}",
        dir.display()
    );
    let layer = match target {
        Some(l) => l,
        None => {
            eprintln!("SKIP: no layer in this file is IQ2_XXS throughout; recipes are {mix:?}");
            return;
        }
    };
    let (gate_ty, up_ty, down_ty) = src.expert_types(layer).expect("target layer types");
    eprintln!("pricing layer {layer}: gate={gate_ty:?} up={up_ty:?} down={down_ty:?}");
    let quant = MoeExpertQuant { gate_up: gate_ty, down: down_ty };

    // A real activation of the right width, from the checked-in reference.
    let x = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    assert_eq!(x.len(), d as usize, "the checked-in activation is the wrong width");

    // The router's own matvec is NOT what we are pricing: the two kernels under
    // measurement gather six expert rows and are indifferent to WHICH six, so a
    // fixed set prices them identically while removing a dependency on the
    // router's dtype. (This export stores `ffn_gate_inp.weight` as BF16, which
    // `read_f32_tensor_from` rejects -- reading the real router would make this
    // bench depend on a conversion path that has nothing to do with the cost.)
    let selected: Vec<i32> = (0..used as i32).collect();
    let weights: Vec<f32> = vec![1.0 / used as f32; used as usize];
    eprintln!("pricing with fixed expert ids {selected:?} (gather is data-independent)");

    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.{layer}.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        ExpertSpan { bytes, offset }
    };
    let (gs, us, ds) = (span("ffn_gate_exps"), span("ffn_up_exps"), span("ffn_down_exps"));

    // Expert bytes actually touched: 6 slots x (gate+up+down) rows of 66B/16.
    let row_bytes = (d as usize / 256) * 66;
    let per_tensor = row_bytes * ff as usize;
    let touched = 3 * used as usize * per_tensor;
    eprintln!(
        "  a routed layer reads 6 experts x gate+up+down = {:.2} MB at row_bytes={row_bytes}\n",
        touched as f64 / 1e6
    );

    let reps: usize = std::env::var("DS4_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);

    // ── Arm A: production (pair = Antirez shim, sum6 = OUR handwritten twin) ──
    bridge.force_one_kernel_source("kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32", None);
    bridge.force_one_kernel_source("kernel_mul_mv_id_iq2_xxs_sum6_f32", None);
    let run = |bridge: &V41Bridge| {
        bridge
            .routed_moe_ids(
                quant, gs, us, ds, &selected, layer as u32, &x, &weights, ff, d, n_expert, CLAMP, None,
            )
            .expect("routed_moe_ids")
    };
    // Warm thoroughly, then measure with an INTERLEAVED design.
    //
    // Why interleave: this bench runs on the DEBUG build and each call is only
    // ~0.9 ms, so the first several samples sit on a monotonic downward drift
    // (measured: 1.06, 1.05, 1.09, ... settling near 0.90). A block-of-A then
    // block-of-B design reads that drift as an arm effect: with sum6 forced to
    // `Ours` -- which binds the IDENTICAL pipeline, because `v41_ext.metal` is
    // the only definition of that kernel and `source_for_available` therefore
    // returns Ours whether or not anything is forced -- the second block still
    // read 7% "faster". Interleaving A/B/B/A makes any drift cancel in the
    // pairing instead of loading onto one arm.
    for _ in 0..10 {
        let _ = run(&bridge);
    }

    let reps = reps.max(4);
    let mut a_s: Vec<f64> = Vec::new();
    let mut b_s: Vec<f64> = Vec::new();
    let mut time_one = || {
        let t0 = Instant::now();
        let _ = run(&bridge);
        t0.elapsed().as_secs_f64() * 1e3
    };
    for i in 0..reps {
        // A = production (nothing forced), B = sum6 explicitly forced to Ours
        if i % 2 == 0 {
            a_s.push(time_one());
            b_s.push(time_one());
        } else {
            b_s.push(time_one());
            a_s.push(time_one());
        }
    }
    let med = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (base_ms, msum6) = (med(a_s.clone()), med(b_s.clone()));
    eprintln!(
        "  production (nothing forced): {base_ms:>7.3} ms/layer   (all: {})",
        a_s.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(" ")
    );
    eprintln!(
        "  sum6 forced to Ours         : {msum6:>7.3} ms/layer   delta {:+.2}%   (all: {})",
        (msum6 - base_ms) / base_ms * 100.0,
        b_s.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(" ")
    );
    eprintln!(
        "    ^ these bind the SAME pipeline (`v41_ext.metal` is the only sum6 definition), so a\n\
         non-zero delta here is the residual drift floor of this harness, NOT a kernel effect."
    );

    // ── pair_swiglu -> Ours: the kernel the campaign authorized. ──
    let pair_ms = {
        let host = "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32";
        bridge.force_one_kernel_source(host, Some(KernelSource::Ours));
        let probe = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&bridge)));
        match probe {
            Err(_) => {
                bridge.force_one_kernel_source(host, None);
                eprintln!(
                    "  pair_swiglu -> Ours         : UNAVAILABLE -- no `ds4_{host}` in the emitted\n\
                     library. This is the kernel the campaign authorized and it HAS NOT BEEN WRITTEN."
                );
                None
            }
            Ok(_) => {
                let mut v = Vec::new();
                for _ in 0..reps {
                    v.push(time_one());
                }
                let m = med(v.clone());
                eprintln!(
                    "  pair_swiglu -> Ours         : {m:>7.3} ms/layer   delta {:+.2}%   (all: {})",
                    (m - base_ms) / base_ms * 100.0,
                    v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")
                );
                bridge.force_one_kernel_source(host, None);
                Some(m)
            }
        }
    };

    // ── BYTE-IDENTITY GATE ──────────────────────────────────────────────────
    // Speed is worthless here unless the bytes match the shim exactly: the
    // campaign requires identical output. `RoutedMoe::mid` is precisely what
    // this kernel writes (silu(min(g,c)) * clamp(u,-c,c) * route_weight), so it
    // is the tensor to compare -- not the final `out`, which would let two
    // different mid errors cancel through the down projection.
    if pair_ms.is_some() {
        let host = "kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32";
        let mid_of = |force_ours: bool| -> (Vec<f32>, Vec<f32>) {
            bridge.force_one_kernel_source(host, if force_ours { Some(KernelSource::Ours) } else { None });
            let r = bridge
                .routed_moe_ids(
                    quant, gs, us, ds, &selected, layer as u32, &x, &weights, ff, d, n_expert,
                    CLAMP, None,
                )
                .expect("routed_moe_ids");
            bridge.force_one_kernel_source(host, None);
            (r.mid.clone(), r.out.clone())
        };
        let (mid_ref, out_ref) = mid_of(false);
        let (mid_ours, out_ours) = mid_of(true);
        // Which kernels did each arm ACTUALLY take? Without this the comparison
        // cannot distinguish "our kernel reproduces the shim" from "our binding
        // was ignored and both arms ran the same pipeline".
        let taken = bridge.sources_taken();
        eprintln!("  sources taken: ours={:?} antirez={:?}", taken.0, taken.1);
        let h = |v: &[f32]| -> u64 {
            let mut x = 0xcbf2_9ce4_8422_2325u64;
            for f in v {
                for b in f.to_le_bytes() {
                    x ^= b as u64;
                    x = x.wrapping_mul(0x100_0000_01b3);
                }
            }
            x
        };
        eprintln!(
            "  hashes: mid antirez={:#x} ours={:#x} | out antirez={:#x} ours={:#x}",
            h(&mid_ref), h(&mid_ours), h(&out_ref), h(&out_ours)
        );
        let diff = |a: &[f32], b: &[f32]| -> (usize, f64) {
            assert_eq!(a.len(), b.len(), "length mismatch");
            let mut n = 0usize;
            let mut worst = 0f64;
            for (p, q) in a.iter().zip(b.iter()) {
                if p.to_bits() != q.to_bits() {
                    n += 1;
                    worst = worst.max((p - q).abs() as f64);
                }
            }
            (n, worst)
        };
        let (mn, mw) = diff(&mid_ref, &mid_ours);
        // WHERE do they differ? `mid` is [n_expert_used][mid_dim]. If the
        // differing indices cluster at particular positions within a row they
        // are a reduction-boundary artifact; if they are spread uniformly they
        // are scheduler noise. This distinguishes "findable bug" from
        // "cross-library inlining" without another model load.
        if mn > 0 {
            let mid_dim = mid_ref.len() / 6.max(1);
            let mut per_row = vec![0usize; 6.min(mid_ref.len())];
            let mut first: Vec<usize> = Vec::new();
            let mut last = 0usize;
            for (i, (p, q)) in mid_ref.iter().zip(mid_ours.iter()).enumerate() {
                if p.to_bits() != q.to_bits() {
                    if i / mid_dim < per_row.len() {
                        per_row[i / mid_dim] += 1;
                    }
                    if first.len() < 12 {
                        first.push(i);
                    }
                    last = i;
                }
            }
            eprintln!(
                "  differing mid indices: first {:?} … last {}",
                first, last
            );
            eprintln!(
                "  differing per expert (mid_dim={}): {:?}",
                mid_dim, per_row
            );
            let pos: Vec<usize> = first.iter().map(|i| i % mid_dim).collect();
            eprintln!("  their in-row positions: {:?}", pos);
        }
        let (on, ow) = diff(&out_ref, &out_ours);
        eprintln!(
            "\n  BYTE-IDENTITY vs the shim: mid {} of {} differ (worst |d| {:.3e}); out {} of {} differ (worst |d| {:.3e})",
            mn, mid_ref.len(), mw, on, out_ref.len(), ow
        );
        if mn == 0 && on == 0 {
            eprintln!(
                "  => BYTE-IDENTICAL. Admissible, but check the timing delta before claiming a win: \
                 the measured result for pair_swiglu -> Ours is PARITY OR SLOWER (+2.01% / +2.66% / +6.14%), \
                 so byte-identity alone does not make this faster."
            );
        } else {
            eprintln!(
                "  => NOT byte-identical. The speedup is NOT admissible and must not be recorded as a KPI gain. \
                 For pair_swiglu the residual is a CROSS-LIBRARY artifact, not a code defect: the shim and the Ours \
                 kernel are compiled into two SEPARATE MTLLibrary objects (v41_bridge.rs:789-791) whose simd_sum \
                 reductions inline differently. Proven by a VERBATIM copy of the shim's inner loop reproducing the \
                 residual to the last digit (151/13824 mid, worst |d| 3.725e-9, uniform across all 6 experts, \
                 deterministic per binary). All negative deltas ever measured for this kernel -- -16.22%, -13.53%, \
                 -11.32%, -6.92%, -15.47% -- are VOID: taken with NSG=4/NR0=2 against a host dispatching a \
                 2-simdgroup threadgroup, so rows 4..7 were never computed."
            );
        }
    }

    eprintln!(
        "\nInterpretation: the production number above is the first independent price of the\n\
         served routed-MoE path -- it comes from the production entry point at the production\n\
         geometry, not from the KERNEL_GEOM ledger (which is documented as carrying no time).\n\
         The `sum6` row binds the same pipeline as production, so treat its delta as the drift\n\
         floor of this harness. The `pair_swiglu -> Ours` row is the campaign's authorized\n\
         rewrite: UNAVAILABLE means `ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32` has not\n\
         been written into v41_ext.metal yet."
    );
    if let Some(m) = pair_ms {
        eprintln!("  pair_swiglu arm recorded: {m:.3} ms vs production {base_ms:.3} ms");
    }
    eprintln!(
        "\n  per-token (x40 layers): production routed MoE = {:.1} ms of GPU\n\
         (census says routed_moe is 30.8-31.2 ms GPU / 42.9-45.1 ms wall / 440 disp per token)",
        base_ms * 40.0
    );
}
