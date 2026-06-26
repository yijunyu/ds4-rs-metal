//! prefill_op_budget — where does Qwen prefill time actually go, per op?
//!
//! After the tiled Q6_K GEMM (09402a639) the matmuls account for only ~54% of prefill
//! (~8.9 s of a measured 16.45 s on a 2160-token prompt), so roughly half the remaining
//! 12.6× gap to llama.cpp is NOT in the matmuls. Guessing which op costs what has already
//! failed twice this cycle (a Q4_K dequant-redundancy theory and a weight-reupload theory,
//! both wrong), so this measures every op in the layer at real prefill shapes and prints a
//! per-layer budget.
//!
//! Attention is measured across several `pos` values because its cost grows with context:
//! a chunk at position p attends to p+k keys, so a late chunk in a long prompt is far more
//! expensive than an early one. A single-`pos` number would understate it badly.
//!
//!   cargo test -p ds4_metal --release --test prefill_op_budget -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;
use std::time::Instant;

// Qwen3-4B-Q4_K_M geometry.
const HIDDEN: usize = 2560;
const NH: usize = 32;
const NKV: usize = 8;
const DH: usize = 128;
const INTER: usize = 9728;
const LAYERS: usize = 36;
const CHUNK: usize = 256; // DS4_QWEN_PREFILL_CHUNK default
const EPS: f32 = 1e-6;
const THETA: f32 = 1_000_000.0;

fn qrow() -> usize {
    NH * DH
}
fn kv_row() -> usize {
    NKV * DH
}

fn fill(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i % 97) as f32) * 0.013 - 0.4).sin())
        .collect()
}

/// Time `f` over `iters`, each in its own scope so the flush cost is included consistently.
fn timed(label: &str, iters: usize, mut f: impl FnMut(&MetalDispatcher) -> f64) -> f64 {
    let d = MetalDispatcher::new().expect("dispatcher");
    f(&d); // warm: compile pipelines, fault buffers
    let t0 = Instant::now();
    for _ in 0..iters {
        f(&d);
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!("  {label:38} {ms:8.3} ms");
    ms
}

#[test]
#[ignore]
fn qwen_prefill_per_op_budget() {
    println!("\nPer-op cost at Qwen3-4B prefill shapes (chunk={CHUNK} rows)\n");

    let x = fill(CHUNK * HIDDEN);
    let w_h = fill(HIDDEN);
    let w_dh = fill(DH);
    let q = fill(CHUNK * qrow());
    let kv = fill(CHUNK * kv_row());
    let inter_buf = fill(CHUNK * INTER);

    let rms_x = timed("rms_norm rows(k, hidden)", 20, |d| {
        let s = d.batch_scope();
        let xb = d.resident_f32(&x);
        let wb = d.resident_f32(&w_h);
        let o = s
            .encode_glm_rms_norm_rows(&xb, &wb, CHUNK, HIDDEN, EPS)
            .unwrap();
        s.flush_and_read(&o);
        0.0
    });
    let rms_q = timed("rms_norm qk (k*nh, dh)", 20, |d| {
        let s = d.batch_scope();
        let qb = d.resident_f32(&q);
        let wb = d.resident_f32(&w_dh);
        let o = s
            .encode_glm_rms_norm_rows(&qb, &wb, CHUNK * NH, DH, EPS)
            .unwrap();
        s.flush_and_read(&o);
        0.0
    });
    let rope_q = timed("rope_neox q", 20, |d| {
        let s = d.batch_scope();
        let qb = d.resident_f32(&q);
        let o = s
            .encode_qwen_rope_neox(&qb, CHUNK, NH, DH, 0, THETA)
            .unwrap();
        s.flush_and_read(&o);
        0.0
    });
    let kvst = timed("kv_store", 20, |d| {
        let s = d.batch_scope();
        let kb = d.resident_f32(&kv);
        let vb = d.resident_f32(&kv);
        let ring_bytes = 16384 * kv_row() * 4;
        let kr = d.kv_buffer_or_alloc(9000, ring_bytes);
        let vr = d.kv_buffer_or_alloc(9001, ring_bytes);
        s.encode_qwen_kv_store(&kb, &vb, &kr, &vr, kv_row(), 0, CHUNK)
            .unwrap();
        let probe = d.resident_f32(&[0.0f32; 4]);
        s.flush_and_read(&probe);
        0.0
    });
    let silu = timed("silu_mul (k, inter)", 20, |d| {
        let s = d.batch_scope();
        let g = d.resident_f32(&inter_buf);
        let u = d.resident_f32(&inter_buf);
        let o = s.encode_glm_silu_mul(&g, &u).unwrap();
        s.flush_and_read(&o);
        0.0
    });
    let vadd = timed("vec_add (k, hidden)", 20, |d| {
        let s = d.batch_scope();
        let a = d.resident_f32(&x);
        let b = d.resident_f32(&x);
        let o = s.encode_glm_vec_add(&a, &b).unwrap();
        s.flush_and_read(&o);
        0.0
    });

    // Attention grows with context; measure the curve, not one point.
    println!();
    let mut attn_at = Vec::new();
    for &pos in &[0usize, 512, 1024, 2048, 4096] {
        let ms = timed(&format!("attn_verify pos={pos}"), 10, |d| {
            let s = d.batch_scope();
            let qb = d.resident_f32(&q);
            let ring_bytes = 16384 * kv_row() * 4;
            let kr = d.kv_buffer_or_alloc(9002, ring_bytes);
            let vr = d.kv_buffer_or_alloc(9003, ring_bytes);
            let o = s
                .encode_qwen_attn_verify(
                    &qb,
                    &kr,
                    &vr,
                    CHUNK,
                    NH,
                    DH,
                    kv_row(),
                    NH / NKV,
                    pos,
                    1.0 / (DH as f32).sqrt(),
                )
                .unwrap();
            s.flush_and_read(&o);
            0.0
        });
        attn_at.push((pos, ms));
    }

    // Per-layer non-matmul total, using attention at a mid-prompt position (pos=1024) as a
    // representative value for a ~2160-token prompt.
    let attn_mid = attn_at
        .iter()
        .find(|(p, _)| *p == 1024)
        .map(|(_, m)| *m)
        .unwrap_or(0.0);
    let per_layer_nonmm =
        rms_x * 2.0 + rms_q * 2.0 + rope_q * 2.0 + kvst + silu + vadd * 2.0 + attn_mid;
    println!();
    println!("per-layer non-matmul total (attn@1024): {per_layer_nonmm:.3} ms");
    println!(
        "x{LAYERS} layers                        : {:.3} ms per chunk",
        per_layer_nonmm * LAYERS as f64
    );
    println!(
        "for a 2160-token prompt (8.4 chunks)  : {:.2} s",
        per_layer_nonmm * LAYERS as f64 * 8.4 / 1e3
    );
    println!(
        "\n(measured end-to-end prefill for that prompt was 16.45 s, of which matmuls ~8.9 s)"
    );
}

/// TRUE per-op cost: flush amortized over N encodes AND inputs uploaded once.
///
/// Two taxes had to come out before these numbers meant anything. (1) The original budget in
/// this file wrapped each op in its own scope, carrying a ~2.4 ms command-buffer flush. (2) A
/// first amortized attempt still called `resident_f32` inside the timed loop, so every
/// iteration re-uploaded its inputs — 20 MB for silu_mul, which plausibly WAS the entire
/// measurement. Real prefill uploads nothing per op: buffers are already resident and the
/// whole chunk is one command buffer.
#[test]
#[ignore]
fn elementwise_cost_amortized() {
    println!("\nAmortized elementwise cost (inputs resident, N ops per flush)\n");
    let x = fill(CHUNK * HIDDEN);
    let w_h = fill(HIDDEN);
    let w_dh = fill(DH);
    let qv = fill(CHUNK * qrow());
    let inter_buf = fill(CHUNK * INTER);
    let n = 32usize;
    let iters = 5;
    let d = MetalDispatcher::new().expect("dispatcher");

    macro_rules! bench {
        ($label:expr, |$s:ident, $($bind:ident),*| $body:expr, $($init:expr),*) => {{
            // warm
            {
                let $s = d.batch_scope();
                $(let $bind = $init;)*
                let o = $body;
                $s.flush_and_read(&o);
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                let $s = d.batch_scope();
                $(let $bind = $init;)*          // uploaded ONCE per scope, not per op
                let mut last = None;
                for _ in 0..n { last = Some($body); }
                $s.flush_and_read(last.as_ref().unwrap());
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters * n) as f64;
            println!("  {:34} {:8.4} ms/op", $label, ms);
            ms
        }};
    }

    let rms = bench!(
        "rms_norm rows(k,hidden)",
        |s, xb, wb| s
            .encode_glm_rms_norm_rows(&xb, &wb, CHUNK, HIDDEN, EPS)
            .unwrap(),
        d.resident_f32(&x),
        d.resident_f32(&w_h)
    );
    let rmsq = bench!(
        "rms_norm qk (k*nh,dh)",
        |s, qb, wb| s
            .encode_glm_rms_norm_rows(&qb, &wb, CHUNK * NH, DH, EPS)
            .unwrap(),
        d.resident_f32(&qv),
        d.resident_f32(&w_dh)
    );
    let silu = bench!(
        "silu_mul (k,inter)",
        |s, g, u| s.encode_glm_silu_mul(&g, &u).unwrap(),
        d.resident_f32(&inter_buf),
        d.resident_f32(&inter_buf)
    );
    let vadd = bench!(
        "vec_add (k,hidden)",
        |s, a, b| s.encode_glm_vec_add(&a, &b).unwrap(),
        d.resident_f32(&x),
        d.resident_f32(&x)
    );
    let rope = bench!(
        "rope_neox q",
        |s, qb| s
            .encode_qwen_rope_neox(&qb, CHUNK, NH, DH, 0, THETA)
            .unwrap(),
        d.resident_f32(&qv)
    );

    let per_layer = rms * 2.0 + rmsq * 2.0 + rope * 2.0 + silu + vadd * 2.0;
    println!("\n  per-layer elementwise: {per_layer:.3} ms");
    println!(
        "  x{LAYERS} layers x 8.4 chunks: {:.2} s  of a 6.71 s prefill",
        per_layer * LAYERS as f64 * 8.4 / 1e3
    );
}

/// Is the unexplained 43% of prefill just BUFFER ALLOCATION?
///
/// `alloc_f32` calls `new_output_buffer` — a fresh Metal buffer per encoded op, with no
/// pool. One prefill layer allocates ~17 buffers totalling ~64 MB (gate/up/act are 2.5M
/// floats each), so a 36-layer chunk churns ~2.3 GB of fresh StorageModeShared allocations,
/// each of which the OS must map and zero-fill on first touch. This times exactly that mix
/// against the 9.53 ms/layer residual the clean budget left unexplained.
#[test]
#[ignore]
fn allocation_cost_per_layer() {
    // Buffer sizes one layer of qwen2_forward_gpu_chunk allocates, in elements.
    let per_layer: Vec<usize> = vec![
        CHUNK * HIDDEN,   // xin (attn_norm)
        CHUNK * qrow(),   // q
        CHUNK * kv_row(), // k
        CHUNK * kv_row(), // v
        CHUNK * qrow(),   // q_norm
        CHUNK * kv_row(), // k_norm
        CHUNK * qrow(),   // rope q
        CHUNK * kv_row(), // rope k
        CHUNK * qrow(),   // attn out
        CHUNK * HIDDEN,   // o proj
        CHUNK * HIDDEN,   // residual add
        CHUNK * HIDDEN,   // xin2 (ffn_norm)
        CHUNK * INTER,    // gate
        CHUNK * INTER,    // up
        CHUNK * INTER,    // act (silu_mul)
        CHUNK * HIDDEN,   // down
        CHUNK * HIDDEN,   // residual add
    ];
    let total_elems: usize = per_layer.iter().sum();
    println!(
        "\n{} buffers/layer, {:.1} MB/layer\n",
        per_layer.len(),
        total_elems as f64 * 4.0 / 1e6
    );

    let d = MetalDispatcher::new().expect("dispatcher");
    let iters = 20;

    // (a) allocation alone
    let t0 = Instant::now();
    for _ in 0..iters {
        let scope = d.batch_scope();
        let bufs: Vec<_> = per_layer.iter().map(|&n| scope.alloc_f32(n)).collect();
        std::hint::black_box(&bufs);
    }
    let alloc_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

    // (b) allocation + a full write, via the public resident path. `alloc_f32` hands back
    // untouched StorageModeShared pages; the OS still has to map and zero-fill them when
    // something first writes, and in real prefill that "something" is the GPU. Source Vecs
    // are hoisted so only the allocate+write is timed.
    let srcs: Vec<Vec<f32>> = per_layer.iter().map(|&n| vec![0.0f32; n]).collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        let bufs: Vec<_> = srcs.iter().map(|v| d.resident_f32(v)).collect();
        std::hint::black_box(&bufs);
    }
    let touch_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

    println!("  alloc only              {alloc_ms:7.3} ms/layer");
    println!("  alloc + write           {touch_ms:7.3} ms/layer");
    println!("\n  NOTE: this does NOT isolate the page-fault tax — the write is bandwidth the");
    println!("  GPU pays either way, and there is no public API to write into a reused buffer.");
    println!("  More importantly the per-op benches ALREADY include alloc_f32 and its faults,");
    println!("  so allocation cannot be the unexplained residual: it is already counted.");
}

/// Independent vs DEPENDENT ops — is the "unexplained residual" a measurement artifact?
///
/// The amortized per-op benches encode N INDEPENDENT copies of an op into one command buffer,
/// which the GPU is free to overlap. Real prefill is a dependency CHAIN: every op consumes the
/// previous op's output, so each pays full latency with no overlap. If the chained cost per op
/// is much higher, then the per-op budget figures are throughput lower-bounds, the "43%
/// residual" is largely that gap, and the lever is fewer/larger serialization points rather
/// than any missing cost.
#[test]
#[ignore]
fn independent_vs_dependent_chain() {
    println!("\nIndependent vs dependent op chains (32 ops per flush)\n");
    let d = MetalDispatcher::new().expect("dispatcher");
    let x = fill(CHUNK * HIDDEN);
    let n = 32usize;
    let iters = 5;

    // Independent: N vec_adds over the same two inputs; no op depends on another.
    let t0 = Instant::now();
    for _ in 0..iters {
        let s = d.batch_scope();
        let a = d.resident_f32(&x);
        let b = d.resident_f32(&x);
        let mut last = None;
        for _ in 0..n {
            last = Some(s.encode_glm_vec_add(&a, &b).unwrap());
        }
        s.flush_and_read(last.as_ref().unwrap());
    }
    let indep = t0.elapsed().as_secs_f64() * 1e3 / (iters * n) as f64;

    // Dependent: each vec_add consumes the previous result — the shape real prefill has.
    let t0 = Instant::now();
    for _ in 0..iters {
        let s = d.batch_scope();
        let b = d.resident_f32(&x);
        let mut cur = d.resident_f32(&x);
        for _ in 0..n {
            cur = s.encode_glm_vec_add(&cur, &b).unwrap();
        }
        s.flush_and_read(&cur);
    }
    let dep = t0.elapsed().as_secs_f64() * 1e3 / (iters * n) as f64;

    println!("  independent   {indep:7.4} ms/op");
    println!("  dependent     {dep:7.4} ms/op   ({:.2}x)", dep / indep);
    println!("\n  If dependent >> independent, the per-op budget figures are throughput");
    println!("  lower-bounds and the residual is serialization, not a missing cost.");
}

/// Best-of-N attention measurement — the rig any future attention work should use.
///
/// The single-shot numbers elsewhere in this file are NOT trustworthy for small deltas: five
/// identical runs of the same binary at pos=2048 gave 6.42 / 6.47 / 6.42 / 8.04 / 8.04 ms — a
/// 25% spread, and BIMODAL (a GPU clock/residency state, not gradual drift). A 10-20% kernel
/// improvement is invisible against that, and a single-run comparison will "show" wins that
/// are not real -- which is exactly what happened when a softmax change was credited with
/// 1.23x off single samples.
///
/// So: repeat, report the MINIMUM (the fast mode is the one that reflects the kernel), and
/// print the spread so a noisy sample cannot be quoted as a result. Compare min-to-min.
///
///   ATTN_REPS=9 cargo test -p ds4_metal --release --test prefill_op_budget \
///     -- --ignored --nocapture attention_best_of_n
#[test]
#[ignore]
fn attention_best_of_n() {
    let reps: usize = std::env::var("ATTN_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    println!("\nAttention best-of-{reps} (min is the number to compare; spread flags noise)\n");
    println!(
        "{:>6} {:>9} {:>9} {:>9} {:>8}",
        "pos", "min ms", "median", "max", "spread"
    );
    let d = MetalDispatcher::new().expect("dispatcher");
    let q = fill(CHUNK * qrow());
    let ring_bytes = 16384 * kv_row() * 4;
    // Uploaded ONCE. Leaving `resident_f32` inside the timed loop re-uploads 4.2 MB per
    // iteration, which both inflates the number and adds variance — the same mistake that
    // made the elementwise benches read ~3x high.
    let qb = d.resident_f32(&q);
    let kr = d.kv_buffer_or_alloc(9102, ring_bytes);
    let vr = d.kv_buffer_or_alloc(9103, ring_bytes);

    for &pos in &[0usize, 512, 1024, 2048, 4096] {
        let mut v = Vec::with_capacity(reps);
        // one untimed warm pass so pipeline compile / first-touch never lands in a sample
        for r in 0..reps + 1 {
            let t0 = Instant::now();
            {
                let s = d.batch_scope();
                let o = s
                    .encode_qwen_attn_verify(
                        &qb,
                        &kr,
                        &vr,
                        CHUNK,
                        NH,
                        DH,
                        kv_row(),
                        NH / NKV,
                        pos,
                        1.0 / (DH as f32).sqrt(),
                    )
                    .unwrap();
                let _ = s.flush_and_read(&o);
            }
            if r > 0 {
                v.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (mn, md, mx) = (v[0], v[v.len() / 2], v[v.len() - 1]);
        let spread = 100.0 * (mx - mn) / mn;
        let flag = if spread > 10.0 { "  <- NOISY" } else { "" };
        println!("{pos:>6} {mn:>9.3} {md:>9.3} {mx:>9.3} {spread:>7.0}%{flag}");
    }
    println!(
        "\n  Compare MIN to MIN across builds. A delta smaller than the spread is not a result."
    );
}

/// INTERLEAVED A/B — the rig that actually works on this box.
///
/// `attention_best_of_n` exposes the noise but cannot defeat it: this GPU's throughput is
/// state-dependent (bimodal clock/residency), so repeating one variant then the other lets
/// drift land entirely on one arm. Two runs of IDENTICAL code differed 25%, and adding reps
/// moved the minimum the wrong way.
///
/// So run A,B,A,B,... inside ONE process and compare min-to-min. Drift then affects both arms
/// roughly equally, and the ratio is meaningful even when the absolute numbers are not.
///
///   ATTN_A=mma ATTN_B=tiled ATTN_REPS=11 cargo test -p ds4_metal --release \
///     --test prefill_op_budget -- --ignored --nocapture attention_ab_interleaved
#[test]
#[ignore]
fn attention_ab_interleaved() {
    let a = std::env::var("ATTN_A").unwrap_or_else(|_| "mma".into());
    let b = std::env::var("ATTN_B").unwrap_or_else(|_| "tiled".into());
    let reps: usize = std::env::var("ATTN_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let pos: usize = std::env::var("ATTN_POS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    println!("\ninterleaved A/B at pos={pos}, {reps} reps each   A={a}  B={b}\n");

    let d = MetalDispatcher::new().expect("dispatcher");
    let q = fill(CHUNK * qrow());
    let ring_bytes = 16384 * kv_row() * 4;
    let qb = d.resident_f32(&q);
    let kr = d.kv_buffer_or_alloc(9104, ring_bytes);
    let vr = d.kv_buffer_or_alloc(9105, ring_bytes);

    let once = |mode: &str| -> f64 {
        std::env::set_var("DS4_QWEN_PREFILL_FLASH", mode);
        let t0 = Instant::now();
        {
            let s = d.batch_scope();
            let o = s
                .encode_qwen_attn_verify(
                    &qb,
                    &kr,
                    &vr,
                    CHUNK,
                    NH,
                    DH,
                    kv_row(),
                    NH / NKV,
                    pos,
                    1.0 / (DH as f32).sqrt(),
                )
                .unwrap();
            let _ = s.flush_and_read(&o);
        }
        t0.elapsed().as_secs_f64() * 1e3
    };
    once(&a);
    once(&b); // warm both pipelines before timing

    let (mut va, mut vb) = (Vec::new(), Vec::new());
    for _ in 0..reps {
        va.push(once(&a));
        vb.push(once(&b)); // interleaved: drift hits both arms
    }
    std::env::remove_var("DS4_QWEN_PREFILL_FLASH");
    let stat = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        (v[0], v[v.len() / 2], 100.0 * (v[v.len() - 1] - v[0]) / v[0])
    };
    let (amin, amed, asp) = stat(&mut va);
    let (bmin, bmed, bsp) = stat(&mut vb);
    println!("  A={a:<6} min={amin:7.3} ms  median={amed:7.3}  spread={asp:4.0}%");
    println!("  B={b:<6} min={bmin:7.3} ms  median={bmed:7.3}  spread={bsp:4.0}%");
    println!("\n  A/B by min    = {:.3}x", bmin / amin);
    println!(
        "  A/B by median = {:.3}x   (agreement between the two = the result is real)",
        bmed / amed
    );
}
