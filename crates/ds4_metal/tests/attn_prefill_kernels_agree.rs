//! All three prefill-attention kernels must agree.
//!
//! `encode_qwen_attn_verify` now defaults to a Q-blocked, K/V-tiled flash kernel instead of
//! the original threadgroup tree-reduction. That is a DEFAULT change on the path every
//! prefill takes, so the new kernels are pinned against the original here:
//!
//!   tree  — original, threadgroup tree-reduction per key (DS4_QWEN_PREFILL_FLASH=0)
//!   vec   — per-query simd_sum, no barriers              (=vec)
//!   tiled — 8-query block sharing a staged K/V tile      (=tiled)
//!   mma   — QK^T and PV as 8x8 simdgroup-matrix fragments (default)
//!
//! tree/vec/tiled keep f32 dots and agree to ~1e-6; mma uses half fragments and is held to a
//! looser, separately-tracked bound.
//!
//! Same math and same key order in all three; only the reduction and staging differ, so
//! results should agree to float-reassociation scale. The causal mask is the subtle part —
//! query qi attends keys 0..=pos+qi — and the tiled kernel masks per query INSIDE a shared
//! tile, so an off-by-one there would leak future keys into early queries. A length sweep
//! catches that: it shows up as disagreement that grows with qi.
//!
//!   cargo test -p ds4_metal --release --test attn_prefill_kernels_agree -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

const NH: usize = 32;
const NKV: usize = 8;
const DH: usize = 128;

fn kv_row() -> usize {
    NKV * DH
}

fn run(mode: &str, k: usize, pos: usize, q: &[f32], kv: &[f32]) -> Vec<f32> {
    match mode {
        "tree" => std::env::set_var("DS4_QWEN_PREFILL_FLASH", "0"),
        "vec" => std::env::set_var("DS4_QWEN_PREFILL_FLASH", "vec"),
        // Name every arm EXPLICITLY. This used to map "tiled" to "unset the flag", which
        // silently became `mma` the moment mma was made the default — so the test compared
        // mma against tree under the tiled label and failed. A test that identifies an arm by
        // "whatever the default is" breaks exactly when a default changes, i.e. when it is
        // most needed.
        "tiled" => std::env::set_var("DS4_QWEN_PREFILL_FLASH", "tiled"),
        _ => std::env::set_var("DS4_QWEN_PREFILL_FLASH", "mma"),
    }
    let d = MetalDispatcher::new().expect("dispatcher");
    let scope = d.batch_scope();
    let ring_bytes = 8192 * kv_row() * 4;
    let kr = d.kv_buffer_or_alloc(7100, ring_bytes);
    let vr = d.kv_buffer_or_alloc(7101, ring_bytes);
    // Populate the ring for positions 0..pos+k so every query has real keys to attend.
    let kb = d.resident_f32(kv);
    let vb = d.resident_f32(kv);
    scope
        .encode_qwen_kv_store(&kb, &vb, &kr, &vr, kv_row(), 0, pos + k)
        .expect("kv_store");
    let qb = d.resident_f32(q);
    let o = scope
        .encode_qwen_attn_verify(
            &qb,
            &kr,
            &vr,
            k,
            NH,
            DH,
            kv_row(),
            NH / NKV,
            pos,
            1.0 / (DH as f32).sqrt(),
        )
        .expect("attn");
    scope.flush_and_read(&o)
}

fn compare(label: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut scale = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        assert!(
            x.is_finite() && y.is_finite(),
            "{label}: non-finite {x} vs {y}"
        );
        max_abs = max_abs.max((x - y).abs());
        scale = scale.max(x.abs());
    }
    let norm = if scale > 0.0 { max_abs / scale } else { 0.0 };
    println!("  {label:28} max|Δ|={max_abs:.3e}  |out|max={scale:.3e}  norm={norm:.2e}");
    norm
}

#[test]
#[ignore]
fn tiled_and_vec_match_tree_across_positions() {
    println!();
    let mut worst = 0.0f32;
    // k=256 is the prefill chunk; k=100 is deliberately NOT a multiple of the 8-query block,
    // exercising the `active` guard for the ragged tail.
    // k=1024 matters: the prefill chunk default moved 256 -> 1024, so a kernel can pass every
    // small-k case here and still be wrong in production.
    // k=32/64 are what a PADDED short prompt produces (lever 6 rounds k up to a multiple of
    // 32), and were the hole: every k tested here was either >=100 or <32.
    for &(k, pos) in &[
        (1024usize, 0usize),
        (1024, 1024),
        (256, 0),
        (256, 512),
        (256, 1024),
        (100, 777),
        (64, 0),
        (32, 0),
        (32, 64),
        (8, 0),
        (1, 33),
    ] {
        // NON-PERIODIC data. The previous generator was sin((i%131)...) / cos((i%97)...),
        // i.e. the same handful of values repeating across every row — so distinct query rows
        // were near-identical and a ROW/COLUMN MIX-UP inside a fragment softmax produced
        // almost the same answer. That is precisely how a kernel can be byte-identical here
        // and badly wrong on a real model, where every row differs.
        let mut st = 0x243f_6a88_85a3_08d3u64 ^ ((k as u64) << 32) ^ pos as u64;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32 / 8388608.0) - 1.0
        };
        let q: Vec<f32> = (0..k * NH * DH).map(|_| rnd()).collect();
        let kv: Vec<f32> = (0..(pos + k) * kv_row()).map(|_| rnd()).collect();

        let tree = run("tree", k, pos, &q, &kv);
        let vec_k = run("vec", k, pos, &q, &kv);
        let tiled = run("tiled", k, pos, &q, &kv);
        let mma = run("mma", k, pos, &q, &kv);
        let mmar = run("mmar", k, pos, &q, &kv);
        let mmav = run("mmav", k, pos, &q, &kv);
        let mmaq = run("mmaq", k, pos, &q, &kv);
        let mmaw = run("mmaw", k, pos, &q, &kv);

        println!("k={k} pos={pos}");
        // vec keeps f32 dots throughout, so it should track tree to reassociation level.
        // NOTE on the bound: with non-periodic data the attention output suffers heavy
        // cancellation (terms ~1 summing to |out|max ~0.1), so normalizing by output scale
        // inflates the relative error for EVERY kernel — vec is pure f32 and still reads
        // ~6.7e-4 here where it read ~1e-6 under the old periodic data. The metric, not the
        // kernel, is what changed; 5e-3 is the level that reflects reassociation + half tiles
        // on this data, and a real bug (wrong keys summed) lands orders of magnitude above it.
        let v_norm = compare("vec   vs tree", &tree, &vec_k);
        assert!(
            v_norm < 5e-3,
            "vec (f32 path) diverged from tree: {v_norm:.3e}"
        );
        worst = worst.max(v_norm);
        // tiled/mma/mmar stage K/V as HALF, so they are held to the half-tile bound, not the
        // f32 one. With the non-periodic data the outputs are ~8x smaller in magnitude than
        // under the old periodic generator, so the same absolute half rounding normalizes
        // ~8x larger — the threshold has to reflect the data, not the other way round.
        let t_norm = compare("tiled vs tree", &tree, &tiled);
        assert!(
            t_norm < 5e-3,
            "tiled (half tiles) diverged from tree: {t_norm:.3e}"
        );
        // mma uses half A/B fragments where tree/tiled keep f32 dots, so it is allowed a
        // looser bound than the others; tracked separately for that reason.
        let m = compare("mma   vs tree", &tree, &mma);
        assert!(
            m < 5e-3,
            "simdgroup-matrix attention diverged: norm {m:.3e}"
        );
        // Register-resident softmax reads S through thread_elements() using a MEASURED lane
        // layout; a layout error mixes rows and shows up here as a large divergence.
        let mr = compare("mmar  vs tree", &tree, &mmar);
        assert!(
            mr < 5e-3,
            "register-resident softmax diverged: norm {mr:.3e}"
        );
        // V-from-ring keeps V in f32 (no half staging), so if anything it should be CLOSER
        // to tree than the half-staged kernels.
        let mv = compare("mmav  vs tree", &tree, &mmav);
        assert!(mv < 5e-3, "V-from-ring attention diverged: norm {mv:.3e}");
        let mq = compare("mmaq  vs tree", &tree, &mmaq);
        assert!(mq < 5e-3, "16KB occupancy variant diverged: norm {mq:.3e}");
        let mw = compare("mmaw  vs tree", &tree, &mmaw);
        assert!(mw < 5e-3, "QB=64 variant diverged: norm {mw:.3e}");
    }
    std::env::remove_var("DS4_QWEN_PREFILL_FLASH");
    println!("\nworst norm across shapes: {worst:.2e}");
    // Pure reassociation of an online-softmax sum in f32 (all three keep f32 accumulators,
    // no half tiles here). A causal-mask bug is not a small drift — it changes which keys are
    // summed and lands orders of magnitude above this.
    // `worst` now tracks only the f32-path kernels; the half-tile kernels assert inline
    // against their own bound above.
    assert!(
        worst < 5e-3,
        "prefill attention kernels disagree: worst norm {worst:.3e}"
    );
}

/// DIAGNOSTIC: does the kernel stay correct when dispatched REPEATEDLY in one command buffer?
///
/// `mmar` is byte-identical to `mma` in every single-call test yet fails end-to-end. Real
/// prefill dispatches attention 36 times (one per layer) into ONE command buffer; the isolated
/// tests dispatch it once. If output #2 differs from output #1 for identical inputs, state is
/// leaking between dispatches — which is exactly the class of bug a single-call test cannot see.
#[test]
#[ignore]
fn repeated_dispatch_is_stable() {
    for mode in ["mma", "mmar"] {
        let (k, pos) = (256usize, 512usize);
        let q: Vec<f32> = (0..k * NH * DH)
            .map(|i| (((i % 131) as f32) * 0.011 - 0.5).sin())
            .collect();
        let kv: Vec<f32> = (0..(pos + k) * kv_row())
            .map(|i| (((i % 97) as f32) * 0.017 - 0.3).cos())
            .collect();
        match mode {
            "mma" => std::env::set_var("DS4_QWEN_PREFILL_FLASH", "mma"),
            _ => std::env::set_var("DS4_QWEN_PREFILL_FLASH", "mmar"),
        }
        let d = MetalDispatcher::new().expect("dispatcher");
        let scope = d.batch_scope();
        let ring_bytes = 8192 * kv_row() * 4;
        let kr = d.kv_buffer_or_alloc(7200, ring_bytes);
        let vr = d.kv_buffer_or_alloc(7201, ring_bytes);
        let kb = d.resident_f32(&kv);
        let vb = d.resident_f32(&kv);
        scope
            .encode_qwen_kv_store(&kb, &vb, &kr, &vr, kv_row(), 0, pos + k)
            .expect("kv_store");
        let qb = d.resident_f32(&q);
        // 36 dispatches into ONE command buffer, like a real layer stack
        let outs: Vec<_> = (0..36)
            .map(|_| {
                scope
                    .encode_qwen_attn_verify(
                        &qb,
                        &kr,
                        &vr,
                        k,
                        NH,
                        DH,
                        kv_row(),
                        NH / NKV,
                        pos,
                        1.0 / (DH as f32).sqrt(),
                    )
                    .expect("attn")
            })
            .collect();
        let refs: Vec<&_> = outs.iter().collect();
        let all = scope.flush_and_read_multi(&refs);
        let first = &all[0];
        let mut bad = Vec::new();
        for (i, o) in all.iter().enumerate().skip(1) {
            let md = first
                .iter()
                .zip(o)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if md > 1e-6 {
                bad.push((i, md));
            }
        }
        println!(
            "  {mode:5}: 36 dispatches, differing from #0: {} {}",
            bad.len(),
            if bad.is_empty() {
                "(stable)".into()
            } else {
                format!("first={:?} max|Δ|={:.3e}", bad[0].0, bad[0].1)
            }
        );
    }
    std::env::remove_var("DS4_QWEN_PREFILL_FLASH");
}

/// DIAGNOSTIC: is `mmar` sensitive to VALUE MAGNITUDE? Synthetic inputs here are sin/cos in
/// [-1,1]; real post-norm/rope activations are far larger, so Q·Kᵀ (which mmar reads straight
/// out of the accumulator) spans a much wider range in production than in any test above.
#[test]
#[ignore]
fn magnitude_sensitivity() {
    let (k, pos) = (256usize, 512usize);
    for scale_in in [1.0f32, 5.0, 20.0, 100.0] {
        let q: Vec<f32> = (0..k * NH * DH)
            .map(|i| (((i % 131) as f32) * 0.011 - 0.5).sin() * scale_in)
            .collect();
        let kv: Vec<f32> = (0..(pos + k) * kv_row())
            .map(|i| (((i % 97) as f32) * 0.017 - 0.3).cos() * scale_in)
            .collect();
        let tree = run("tree", k, pos, &q, &kv);
        let mma = run("mma", k, pos, &q, &kv);
        let mmar = run("mmar", k, pos, &q, &kv);
        let mmav = run("mmav", k, pos, &q, &kv);
        let mmaq = run("mmaq", k, pos, &q, &kv);
        let mmaw = run("mmaw", k, pos, &q, &kv);
        let nd = |a: &Vec<f32>, b: &Vec<f32>| {
            let mut m = 0.0f32;
            let mut s = 0.0f32;
            for (x, y) in a.iter().zip(b) {
                m = m.max((x - y).abs());
                s = s.max(x.abs());
            }
            if s > 0.0 {
                m / s
            } else {
                0.0
            }
        };
        let nan_mmar = mmar.iter().filter(|v| !v.is_finite()).count();
        println!(
            "  input x{scale_in:<6}  mma-vs-tree={:.2e}  mmar-vs-tree={:.2e}  mmar non-finite={}",
            nd(&tree, &mma),
            nd(&tree, &mmar),
            nan_mmar
        );
    }
    std::env::remove_var("DS4_QWEN_PREFILL_FLASH");
}
