//! Does the SERVED routed-MoE path really honour a per-token expert selection?
//!
//! WHY THIS EXISTS. Ledger rows 34-38 argue, from source alone, that widening the
//! served MoE to several tokens is host-side bookkeeping: both served kernels
//! read their expert ids per token (`moe.metal:3605` pair, `moe.metal:5918`
//! sum6), both stride the read by `args.nbi1` (already
//! `selected_experts * 4`, `v41_bridge.rs:8736`), and the pair kernel's `iid1`
//! / sum6's `token` index both the id row and the output row. `encode_routed_moe`
//! was widened on that argument and `routed_moe_ids_batch` publishes it.
//!
//! That argument has never been RUN. The committed three-token proof
//! (`v41_moe.rs:1111`) drives `routed_moe_slots6_batch` on
//! `kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32`, a DIFFERENT kernel whose
//! experts come from host-side pointer bindings, and it gives every token the
//! SAME selection -- so it cannot see a per-token selection even in principle.
//!
//! It does exercise the token AXIS, and since 2026-11-16 it does so exactly:
//! each token there gets its own activations and its own route weights, and the
//! per-token slices of `out` and `mid` are now required to match their
//! single-token counterparts BIT-FOR-BIT (it was a `u64` hash equality at 3
//! tokens before, and the default is still 3; DS4_BENCH_TOKENS sweeps it, and 8
//! passes). So the token axis is proven exact on both guarded kernel pairs. What
//! neither test covers is a per-token SELECTION, which is this file's job.
//!
//! WHAT THIS DOES. Drives the production entry point `routed_moe_ids_batch` at
//! n_tokens = 2 and 4 with a DIFFERENT top-k expert set per token, and compares
//! each token's slice of the widened result against a separate single-token
//! `routed_moe_ids` call made with that token's own selection and activations.
//! The comparison is bit-for-bit on `out`, `mid` and the tail reads, because the
//! widening must not change a single arithmetic step -- only who reads which id.
//!
//! It also reports the DISPATCH COUNT of both shapes. The claim under test is
//! about correctness and dispatch structure, not speed: one widened dispatch
//! pair must cost the same dispatches as one single-token dispatch pair, i.e.
//! the batch is free in submission terms and 4x cheaper per token if the batch
//! is 4 tokens.
//!
//! Opt-in: DS4_BENCH_SERVED_MOE=1. Reads the export read-only.

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::ShardedGguf;
use ds4_metal::v41_bridge::{ExpertSpan, MoeExpertQuant, V41Bridge};
use ds4_metal::v41_gpu::{V41Shape, V41Source};
use std::path::PathBuf;

const CLAMP: f32 = 10.0;

fn model_dir() -> PathBuf {
    std::env::var("DS4_V41_MODEL").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from("/Volumes/Data/coder/IQ2_XXS")
    })
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// `n_tokens` DISTINCT top-k sets, so no token can be served by another token's
/// ids by accident. The sets are disjoint where the expert count allows, which
/// makes a token-axis mix-up produce a large, unmissable difference rather than
/// a plausible one.
fn selections(n_tokens: usize, used: usize, n_expert: usize) -> Vec<Vec<i32>> {
    (0..n_tokens)
        .map(|t| {
            (0..used)
                .map(|s| ((t * used + s) % n_expert.max(1)) as i32)
                .collect()
        })
        .collect()
}

fn diff(a: &[f32], b: &[f32]) -> (usize, f32) {
    let n = a.len().min(b.len());
    let mut count = 0usize;
    let mut worst = 0.0f32;
    for i in 0..n {
        if a[i].to_bits() != b[i].to_bits() {
            count += 1;
            worst = worst.max((a[i] - b[i]).abs());
        }
    }
    (count, worst)
}

#[test]
fn the_widened_served_moe_honours_a_per_token_selection() {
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
        .filter(|p| p.to_string_lossy().ends_with(".gguf"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no .gguf shards in {}", dir.display());
    let g = ShardedGguf::open_paths(&paths).expect("open the shard set");
    let src = V41Source::Sharded(&g);
    let shape = V41Shape::from_gguf(g.meta_gguf()).expect("shape");
    let (d, ff, n_expert, used) =
        (shape.d_embd, shape.n_ff_exp, shape.n_expert, shape.n_expert_used);

    // The served `_id_` family only exists for some recipes, and this export is
    // mixed-type: find a layer that is IQ2_XXS throughout, exactly as the
    // sibling timing probe does.
    let mut mix: Vec<(GgmlType, GgmlType)> = Vec::new();
    let mut target: Option<usize> = None;
    for layer in 0..shape.n_layer as usize {
        let (gate, up, down) = src.expert_types(layer).expect("expert types");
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
        "\n=== served routed MoE per-token selection, {} ===\n\
         d_embd={d} n_ff_exp={ff} n_expert={n_expert} used={used}\n\
         expert recipes present (gate_up, down): {mix:?}",
        dir.display()
    );
    let layer = match target {
        Some(l) => l,
        None => {
            eprintln!("SKIP: no layer is IQ2_XXS throughout; recipes are {mix:?}");
            return;
        }
    };
    let (gate_ty, _, down_ty) = src.expert_types(layer).expect("target layer types");
    let quant = MoeExpertQuant { gate_up: gate_ty, down: down_ty };
    eprintln!("driving layer {layer}: gate_up={gate_ty:?} down={down_ty:?}");

    // One real activation per token. Tokens 1.. reuse the checked-in vector with
    // a per-token scaling, which is enough to make a token-axis mix-up visible
    // without inventing activations the export never saw.
    let x0 = floats(include_bytes!("v41_ref/long/pos15_layer2_ffn_norm.f32"));
    assert_eq!(x0.len(), d as usize, "the checked-in activation is the wrong width");

    let span = |role: &str| -> ExpertSpan<'_> {
        let name = format!("blk.{layer}.{role}.weight");
        let (bytes, offset) = g.shard_and_offset(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        ExpertSpan { bytes, offset }
    };
    let (gs, us, ds) = (span("ffn_gate_exps"), span("ffn_up_exps"), span("ffn_down_exps"));

    // How wide to drive the token axis. 4 is the served batch the goal's
    // four-slot aggregate implies; 8 is the next power of two worth checking
    // because the token axis is a grid axis here, not an accumulator-tiling
    // axis, so the base path's K-batch precision ceiling does not apply by
    // construction -- but that is an argument, not a measurement, and the
    // measured range has to grow before the argument can be leaned on.
    let max_tokens = std::env::var("DS4_BENCH_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4usize);
    assert!(max_tokens >= 1, "DS4_BENCH_TOKENS must be >= 1");
    let sets = selections(max_tokens, used as usize, n_expert as usize);
    let mut xs_flat: Vec<f32> = Vec::with_capacity(d as usize * max_tokens);
    let mut ws_flat: Vec<f32> = Vec::with_capacity(used as usize * max_tokens);
    let mut sel_flat: Vec<i32> = Vec::with_capacity(used as usize * max_tokens);
    for (t, set) in sets.iter().enumerate().take(max_tokens) {
        let scale = 1.0 + t as f32 * 0.25;
        xs_flat.extend(x0.iter().map(|v| v * scale));
        // Deliberately DIFFERENT route weights per token, so a weights-layout
        // mistake cannot hide behind a uniform 1/6 either.
        ws_flat.extend((0..used as usize).map(|s| (t + s + 1) as f32 * 0.1));
        sel_flat.extend(set.iter().copied());
    }
    eprintln!("per-token selections (token-major): {sets:?}");

    // ── The reference: one single-token `routed_moe_ids` call PER TOKEN, each
    // with its own selection, activations and route weights. This is exactly
    // the call production makes today, so it is the oracle by construction.
    let mut ref_out: Vec<Vec<f32>> = Vec::new();
    let mut ref_mid: Vec<Vec<f32>> = Vec::new();
    for t in 0..max_tokens {
        let x = &xs_flat[t * d as usize..(t + 1) * d as usize];
        let w = &ws_flat[t * used as usize..(t + 1) * used as usize];
        let s = &sel_flat[t * used as usize..(t + 1) * used as usize];
        let r = bridge
            .routed_moe_ids(quant, gs, us, ds, s, layer as u32, x, w, ff, d, n_expert, CLAMP, None)
            .unwrap_or_else(|e| panic!("single-token reference token {t}: {e}"));
        ref_out.push(r.out.clone());
        ref_mid.push(r.mid.clone());
    }
    eprintln!(
        "single-token reference: {} calls, out len {} each, mid len {} each",
        max_tokens,
        ref_out[0].len(),
        ref_mid[0].len()
    );

    // ── Arm B: the SAME tokens through the widened entry point, in one dispatch
    // pair. If the widening is what row 37/38 says it is, each token's slice
    // comes back bit-identical to its single-token reference.
    let mut checked = 0usize;
    let mut disp_by_tokens: Vec<(usize, u64, u64)> = Vec::new();
    for n_tokens in 1..=max_tokens {
        let n = n_tokens as u32;
        // Each arm is its own measurement. `kernel_dispatches` reads counters
        // that `reset_cost` zeroes, and nothing else does -- so without this the
        // arm-to-arm difference is a running total, not the arm's own cost, and
        // the growth it shows is the reference loop's dispatches leaking in.
        bridge.reset_cost();
        let x = &xs_flat[..d as usize * n_tokens];
        let w = &ws_flat[..used as usize * n_tokens];
        let s = &sel_flat[..used as usize * n_tokens];
        let r = bridge
            .routed_moe_ids_batch(
                quant, gs, us, ds, s, layer as u32, x, w, ff, d, n_expert, CLAMP, None, n,
            )
            .unwrap_or_else(|e| panic!("widened call at n_tokens={n_tokens}: {e}"));

        let per_tok_out = r.out.len() / n_tokens;
        let per_tok_mid = r.mid.len() / n_tokens;
        eprintln!(
            "\nn_tokens={n_tokens}: out {} ({} per token), mid {} ({} per token), gate {}, up {}",
            r.out.len(),
            per_tok_out,
            r.mid.len(),
            per_tok_mid,
            r.gate.len(),
            r.up.len()
        );
        assert_eq!(per_tok_out, d as usize, "n_tokens={n_tokens}: out is not d per token");
        assert_eq!(
            per_tok_mid,
            used as usize * ff as usize,
            "n_tokens={n_tokens}: mid is not used*ff per token"
        );

        let mut worst_all = 0.0f32;
        for t in 0..n_tokens {
            let got_out = &r.out[t * per_tok_out..(t + 1) * per_tok_out];
            let (oc, ow) = diff(got_out, &ref_out[t]);
            let got_mid = &r.mid[t * per_tok_mid..(t + 1) * per_tok_mid];
            let (mc, mw) = diff(got_mid, &ref_mid[t]);
            worst_all = worst_all.max(ow).max(mw);
            eprintln!(
                "  token {t} (experts {:?}): out {oc} of {} differ (worst |d| {ow:.3e}); \
                 mid {mc} of {} differ (worst |d| {mw:.3e})",
                sets[t],
                ref_out[t].len(),
                ref_mid[t].len()
            );
            assert_eq!(
                (oc, mc),
                (0, 0),
                "n_tokens={n_tokens} token {t}: the widened dispatch did NOT reproduce the \
                 single-token result bit for bit -- the per-token id read is not behaving as \
                 rows 34-38 say it does, and the widening must not be trusted"
            );
            checked += 1;
        }
        eprintln!("  => all {n_tokens} tokens bit-identical to their single-token calls (worst |d| {worst_all:.3e})");

        // The dispatch-shape claim: the widened call must cost the SAME number of
        // kernel dispatches as the single-token one, because it reads 4x the
        // bytes inside the same two kernels. `kernel_dispatches` is the bridge's
        // own count, attributed by the pipeline fetched most recently; the third
        // return value is its conflict count, and a ranking is only usable when
        // that is zero.
        let (_per_kernel, total, conflicts) = bridge.kernel_dispatches();
        let geo = bridge.kernel_geometry().0;
        let named: Vec<String> = geo
            .iter()
            .map(|(n, d, tg, th)| format!("{n} x{d} tg{tg} th{th}"))
            .collect();
        eprintln!(
            "  dispatches for this n_tokens={n_tokens} call: {total} (attribution conflicts {conflicts})\n    {}",
            named.join("\n    ")
        );
        disp_by_tokens.push((n_tokens, total, conflicts));
    }

    // ── The dispatch structure claim, stated as the comparison that matters.
    // Every arm above ran the SAME two kernels; the count must not grow with the
    // token axis, or the batch multiplied work instead of amortising it.
    eprintln!("\nDISPATCH STRUCTURE (one layer, one routed MoE stage):");
    for (n, total, conflicts) in &disp_by_tokens {
        eprintln!("  n_tokens={n}: {total} dispatches (conflicts {conflicts})");
    }
    let first = disp_by_tokens.first().map(|(_, t, _)| *t).unwrap_or(0);
    let last = disp_by_tokens.last().map(|(_, t, _)| *t).unwrap_or(0);
    eprintln!(
        "  per-token cost at {max_tokens} tokens: {:.3}x of one token  \
         (1.000x means the token axis is dispatch-free)\n\
         {checked} token-slices were compared against their own single-token call and all matched",
        last as f64 / first.max(1) as f64
    );
    // A ranking read off a nonzero conflict count is not a ranking: the sum
    // cannot tell, because a misattributed dispatch is still counted once. It
    // measured 0 on every arm, but printing is not asserting.
    for (n, _, conflicts) in &disp_by_tokens {
        assert_eq!(
            *conflicts, 0,
            "at n_tokens={n} the dispatch counters could not attribute {conflicts} dispatches to a \
             kernel: the per-kernel ranking above is unusable, and the amortisation claim rests on it"
        );
    }
    assert_eq!(
        first, last,
        "the widened dispatch issued {last} dispatches where the single-token path issued {first}: \
         the token axis was NOT amortised into the same kernel dispatches"
    );
}
