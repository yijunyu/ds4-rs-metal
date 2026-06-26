//! Standalone throughput probe for the prefill GEMM, isolated from the model.
//!
//! Prefill on Qwen3-4B measured ~60 tok/s against llama.cpp's 1658 tok/s, and reasoning about
//! the kernel produced two wrong theories in a row. This measures the matmul ALONE at the
//! exact prefill shapes so the kernel's achieved TFLOPS can be compared against the device
//! ceiling, separating "the GEMM is slow" from "something around the GEMM is slow".
//!
//! Ignored by default (needs a GPU and takes seconds):
//!   cargo test -p ds4_metal --release --test prefill_matmul_bench -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;
use std::time::Instant;

/// Build a synthetic Q4_K weight blob for a `d_out × d_in` matrix.
/// Layout per 256-weight superblock: d(2) dmin(2) scales(12) qs(128) = 144 bytes.
fn synth_q4_k(d_out: usize, d_in: usize) -> Vec<u8> {
    let n_blk = d_in / 256;
    let mut w = vec![0u8; d_out * n_blk * 144];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    // Keep d/dmin as small finite halves so values stay in range.
    for r in 0..d_out {
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 144;
            w[o] = 0x00;
            w[o + 1] = 0x2c; // half ~0.0625
            w[o + 2] = 0x00;
            w[o + 3] = 0x28; // half ~0.0313
        }
    }
    w
}

/// Q6_K superblock: ql(128) qh(64) scales(16) d(2) = 210 bytes per 256 weights.
fn synth_q6_k(d_out: usize, d_in: usize) -> Vec<u8> {
    let n_blk = d_in / 256;
    let mut w = vec![0u8; d_out * n_blk * 210];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    for r in 0..d_out {
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 210;
            // VARY the per-superblock scale, including DENORMAL halves (exp==0). A fixed
            // 0x1c00 here hid a decoder bug that halved every denormal scale: the kernels
            // agreed with each other because none of them ever saw one.
            let dbits: u16 = [0x1c00u16, 0x3c00, 0x0200, 0x0001, 0x2400, 0xa400][(r + b) % 6];
            w[o + 208] = (dbits & 0xff) as u8;
            w[o + 209] = (dbits >> 8) as u8; // half ~0.0039
        }
    }
    w
}

fn bench_tt(
    label: &str,
    rows: usize,
    d_in: usize,
    d_out: usize,
    iters: usize,
    tt: ds4_engine::gguf::GgmlType,
    w: Vec<u8>,
) {
    let d = MetalDispatcher::new().expect("MetalDispatcher::new");
    let x: Vec<f32> = (0..rows * d_in)
        .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
        .collect();
    {
        let scope = d.batch_scope();
        let xb = d.resident_f32(&x);
        let o = scope
            .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, tt)
            .expect("encode");
        let _ = scope.flush_and_read(&o);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let scope = d.batch_scope();
        let xb = d.resident_f32(&x);
        let o = scope
            .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, tt)
            .expect("encode");
        let _ = scope.flush_and_read(&o);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let gflop = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9;
    println!(
        "{label:34} rows={rows:4} {d_in:5}x{d_out:5}  {:8.2} ms  {:7.0} GFLOP/s",
        dt * 1e3,
        gflop / dt
    );
}

/// The question this file exists to answer: Q4_K takes the tiled GEMM, but a Q4_K_M model
/// keeps ffn_down and attn_v in Q6_K, which has no tiled kernel and falls to the batched
/// matvec. ffn_down is ~25% of prefill FLOPs, so if the matvec is far off the GEMM this is
/// the whole prefill gap.
#[test]
#[ignore]
fn q6_k_vs_q4_k_at_prefill_shapes() {
    println!();
    let rows = 256;
    // Q6_K A/B: the mm shape (64x32) vs the wide-row M256 tile. Q6_K dequant is expensive, so
    // the shape that amortizes it over more output can beat the better compute shape.
    for (label, mode) in [
        ("f16 pre-dequant (default)", ""),
        ("m256 in-loop dequant", ""),
    ] {
        std::env::remove_var("DS4_QWEN_Q6_MMA");
        // second arm disables the pre-dequant cache to expose the old in-loop-dequant kernel
        if label.starts_with("m256") {
            std::env::set_var("DS4_QWEN_Q6_F16", "0");
        } else {
            std::env::remove_var("DS4_QWEN_Q6_F16");
        }
        let _ = mode;
        bench_tt(
            &format!("ffn_down Q6_K {label}"),
            rows,
            9728,
            2560,
            5,
            ds4_engine::gguf::GgmlType::Q6_K,
            synth_q6_k(2560, 9728),
        );
        bench_tt(
            &format!("attn_v   Q6_K {label}"),
            rows,
            2560,
            1024,
            5,
            ds4_engine::gguf::GgmlType::Q6_K,
            synth_q6_k(1024, 2560),
        );
    }
    std::env::remove_var("DS4_QWEN_Q6_MMA");
    println!();
    bench_tt(
        "ffn_down Q6_K (matvec path)",
        rows,
        9728,
        2560,
        5,
        ds4_engine::gguf::GgmlType::Q6_K,
        synth_q6_k(2560, 9728),
    );
    bench_tt(
        "ffn_down Q4_K (tiled GEMM)",
        rows,
        9728,
        2560,
        5,
        ds4_engine::gguf::GgmlType::Q4_K,
        synth_q4_k(2560, 9728),
    );
    bench_tt(
        "attn_v   Q6_K (matvec path)",
        rows,
        2560,
        1024,
        5,
        ds4_engine::gguf::GgmlType::Q6_K,
        synth_q6_k(1024, 2560),
    );
    bench_tt(
        "attn_v   Q4_K (tiled GEMM)",
        rows,
        2560,
        1024,
        5,
        ds4_engine::gguf::GgmlType::Q4_K,
        synth_q4_k(1024, 2560),
    );
}

fn bench(label: &str, rows: usize, d_in: usize, d_out: usize, iters: usize) {
    let d = MetalDispatcher::new().expect("MetalDispatcher::new");
    let w = synth_q4_k(d_out, d_in);
    let x: Vec<f32> = (0..rows * d_in)
        .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
        .collect();

    // Warm: compile the pipeline and fault the buffers in before timing.
    {
        let scope = d.batch_scope();
        let xb = d.resident_f32(&x);
        let o = scope
            .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
            .expect("encode");
        let _ = scope.flush_and_read(&o);
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        let scope = d.batch_scope();
        let xb = d.resident_f32(&x);
        let o = scope
            .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
            .expect("encode");
        let _ = scope.flush_and_read(&o);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let gflop = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9;
    println!(
        "{label:34} rows={rows:4} {d_in:5}x{d_out:5}  {:8.2} ms  {:7.2} GFLOP  {:7.0} GFLOP/s",
        dt * 1e3,
        gflop,
        gflop / dt
    );
}

#[test]
#[ignore]
fn prefill_matmul_throughput() {
    // Qwen3-4B shapes, one 256-token prefill chunk.
    println!();
    bench("ffn_gate/up  (2560->9728)", 256, 2560, 9728, 20);
    bench("ffn_down     (9728->2560)", 256, 9728, 2560, 20);
    bench("attn_q       (2560->4096)", 256, 2560, 4096, 20);
    bench("attn_out     (4096->2560)", 256, 4096, 2560, 20);
    // Row scaling: is throughput per-row flat (matvec-like) or rising (GEMM-like)?
    println!();
    for rows in [32usize, 64, 128, 256, 512] {
        bench("row-scaling ffn_gate", rows, 2560, 9728, 10);
    }
}

/// Tile-shape sweep over the EXISTING mma variants, at the real Qwen3-4B prefill shapes.
///
/// After the Q6_K and attention levers, the GEMM is ~63% of prefill and runs at 1.5-2.2
/// TFLOPS against an implied >13 TFLOPS for llama.cpp. Two theory-first attempts already
/// failed this cycle, so this measures the shapes that exist before any new kernel is
/// written: if an existing tile already wins, the rewrite is unnecessary; if none does, the
/// curve says which direction (bigger tile? more simdgroups? deeper K-block?) is worth code.
///
///   cargo test -p ds4_metal --release --test prefill_matmul_bench -- --ignored --nocapture tile_shape
#[test]
#[ignore]
fn tile_shape_sweep() {
    // tag -> what it selects in encode_glm_matmul_qk
    let tags = [
        ("0", "matvec (no tiling)"),
        ("8", "8x8   1 simdgroup"),
        ("16", "16x16 f32 A/B"),
        ("16h", "16x16 half A/B"),
        ("32h", "32x32 half (current default)"),
        ("32h256", "32x32 half, M256 (8 sg)"),
        ("64", "64x64 f32"),
        ("mm", "ggml mul_mm 64x32, 4 sg"),
    ];
    let shapes = [
        ("ffn_gate 2560->9728", 2560usize, 9728usize),
        ("ffn_down 9728->2560", 9728, 2560),
        ("attn_q   2560->4096", 2560, 4096),
        ("attn_out 4096->2560", 4096, 2560),
    ];
    let rows = 256usize;
    println!("\nQ4_K tile-shape sweep, rows={rows} (GFLOP/s; higher is better)\n");
    print!("{:<30}", "shape");
    for (t, _) in tags {
        print!("{t:>10}");
    }
    println!();
    for (name, d_in, d_out) in shapes {
        let w = synth_q4_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
            .collect();
        print!("{name:<30}");
        for (tag, _) in tags {
            std::env::set_var("DS4_QWEN_MMA", tag);
            let d = MetalDispatcher::new().expect("dispatcher");
            // warm
            {
                let scope = d.batch_scope();
                let xb = d.resident_f32(&x);
                let o = scope
                    .encode_glm_matmul_qk(
                        &w,
                        &xb,
                        rows,
                        d_in,
                        d_out,
                        ds4_engine::gguf::GgmlType::Q4_K,
                    )
                    .expect("encode");
                let _ = scope.flush_and_read(&o);
            }
            let iters = 10;
            let t0 = Instant::now();
            for _ in 0..iters {
                let scope = d.batch_scope();
                let xb = d.resident_f32(&x);
                let o = scope
                    .encode_glm_matmul_qk(
                        &w,
                        &xb,
                        rows,
                        d_in,
                        d_out,
                        ds4_engine::gguf::GgmlType::Q4_K,
                    )
                    .expect("encode");
                let _ = scope.flush_and_read(&o);
            }
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            let gflops = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9 / dt;
            print!("{gflops:>10.0}");
        }
        println!();
    }
    std::env::remove_var("DS4_QWEN_MMA");
    println!("\n(legend)");
    for (t, d) in tags {
        println!("  {t:<8} {d}");
    }
}

/// Kernel throughput WITHOUT per-call dispatch overhead.
///
/// Every other bench here wraps one matmul in its own scope and flushes, so each measurement
/// carries a command-buffer round trip. llama.cpp reaches 13.5 TFLOPS overall on this box
/// using the same legacy simdgroup kernel shape we ported (its Metal 4 tensor path is
/// disabled for pre-M5), so the question is whether our ~4.5 TFLOPS is the KERNEL or the
/// per-dispatch tax around it. This encodes N matmuls into ONE scope and flushes once.
#[test]
#[ignore]
fn gemm_throughput_amortized() {
    println!("\nOne-flush-per-N GEMM throughput (isolates kernel from dispatch tax)\n");
    let rows = 256usize;
    for (name, d_in, d_out) in [
        ("ffn_gate 2560->9728", 2560usize, 9728usize),
        ("attn_q   2560->4096", 2560, 4096),
    ] {
        let w = synth_q4_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
            .collect();
        let d = MetalDispatcher::new().expect("dispatcher");
        for &n in &[1usize, 8, 32] {
            // warm
            {
                let scope = d.batch_scope();
                let xb = d.resident_f32(&x);
                let o = scope
                    .encode_glm_matmul_qk(
                        &w,
                        &xb,
                        rows,
                        d_in,
                        d_out,
                        ds4_engine::gguf::GgmlType::Q4_K,
                    )
                    .expect("e");
                let _ = scope.flush_and_read(&o);
            }
            let iters = 5;
            let t0 = Instant::now();
            for _ in 0..iters {
                let scope = d.batch_scope();
                let xb = d.resident_f32(&x);
                let mut last = None;
                for _ in 0..n {
                    last = Some(
                        scope
                            .encode_glm_matmul_qk(
                                &w,
                                &xb,
                                rows,
                                d_in,
                                d_out,
                                ds4_engine::gguf::GgmlType::Q4_K,
                            )
                            .expect("e"),
                    );
                }
                let _ = scope.flush_and_read(last.as_ref().unwrap());
            }
            let dt = t0.elapsed().as_secs_f64() / (iters * n) as f64;
            let gflops = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9 / dt;
            println!(
                "  {name}  n_per_flush={n:<3} {:7.3} ms/matmul  {gflops:7.0} GFLOP/s",
                dt * 1e3
            );
        }
        println!();
    }
}

/// HOT vs COLD weights — the last candidate for the unexplained prefill residual.
///
/// Every GEMM figure in this file reuses ONE weight matrix across all iterations, so it stays
/// cache//memory-resident. Real prefill walks 36 layers of distinct weights (~2.3 GB) and
/// never re-reads one within a chunk. If cycling through distinct matrices is markedly slower,
/// the per-op budget numbers are optimistic hot-cache figures and the residual is weight
/// streaming — which fusion would not touch at all.
#[test]
#[ignore]
fn hot_vs_cold_weights() {
    let (rows, d_in, d_out) = (256usize, 2560usize, 9728usize);
    let n_mat = 24usize; // ~340 MB of distinct weights, well past any cache
    println!("\nffn_gate {d_in}x{d_out}, rows={rows}: hot (1 matrix) vs cold ({n_mat} matrices)\n");
    let d = MetalDispatcher::new().expect("dispatcher");
    let x: Vec<f32> = (0..rows * d_in)
        .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
        .collect();
    let mats: Vec<Vec<u8>> = (0..n_mat).map(|_| synth_q4_k(d_out, d_in)).collect();
    let gflop = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9;
    let iters = 3;

    for (label, cold) in [("hot  (same matrix)", false), ("cold (distinct)", true)] {
        // warm every pipeline/buffer first
        {
            let s = d.batch_scope();
            let xb = d.resident_f32(&x);
            let mut last = None;
            for m in &mats {
                last = Some(
                    s.encode_glm_matmul_qk(
                        m,
                        &xb,
                        rows,
                        d_in,
                        d_out,
                        ds4_engine::gguf::GgmlType::Q4_K,
                    )
                    .unwrap(),
                );
            }
            s.flush_and_read(last.as_ref().unwrap());
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let s = d.batch_scope();
            let xb = d.resident_f32(&x);
            let mut last = None;
            for i in 0..n_mat {
                let m = if cold { &mats[i] } else { &mats[0] };
                last = Some(
                    s.encode_glm_matmul_qk(
                        m,
                        &xb,
                        rows,
                        d_in,
                        d_out,
                        ds4_engine::gguf::GgmlType::Q4_K,
                    )
                    .unwrap(),
                );
            }
            s.flush_and_read(last.as_ref().unwrap());
        }
        let dt = t0.elapsed().as_secs_f64() / (iters * n_mat) as f64;
        println!(
            "  {label:22} {:7.3} ms/matmul  {:7.0} GFLOP/s",
            dt * 1e3,
            gflop / dt
        );
    }
}

/// GEMM throughput vs ROW COUNT. The prefill chunk moved 256 -> 1024, which amortizes each
/// weight read over 4x more output, so the 8.2 TFLOPS figure measured at rows=256 may already
/// be stale. Establishes the real current rate before chasing the remaining gap.
#[test]
#[ignore]
fn gemm_throughput_vs_rows() {
    println!("\nQ4_K mm GEMM vs row count (flush amortized)\n");
    let d = MetalDispatcher::new().expect("dispatcher");
    for (name, d_in, d_out) in [
        ("ffn_gate 2560->9728", 2560usize, 9728usize),
        ("attn_q   2560->4096", 2560, 4096),
    ] {
        let w = synth_q4_k(d_out, d_in);
        for &rows in &[256usize, 512, 1024, 2048] {
            let x: Vec<f32> = (0..rows * d_in)
                .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
                .collect();
            let n = 8usize;
            {
                let s = d.batch_scope();
                let xb = d.resident_f32(&x);
                let o = s
                    .encode_glm_matmul_qk(
                        &w,
                        &xb,
                        rows,
                        d_in,
                        d_out,
                        ds4_engine::gguf::GgmlType::Q4_K,
                    )
                    .unwrap();
                let _ = s.flush_and_read(&o);
            }
            let iters = 3;
            let t0 = Instant::now();
            for _ in 0..iters {
                let s = d.batch_scope();
                let xb = d.resident_f32(&x);
                let mut last = None;
                for _ in 0..n {
                    last = Some(
                        s.encode_glm_matmul_qk(
                            &w,
                            &xb,
                            rows,
                            d_in,
                            d_out,
                            ds4_engine::gguf::GgmlType::Q4_K,
                        )
                        .unwrap(),
                    );
                }
                let _ = s.flush_and_read(last.as_ref().unwrap());
            }
            let dt = t0.elapsed().as_secs_f64() / (iters * n) as f64;
            let gflops = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9 / dt;
            println!(
                "  {name}  rows={rows:5}  {:7.3} ms  {gflops:7.0} GFLOP/s",
                dt * 1e3
            );
        }
        println!();
    }
}

/// What would pre-dequantizing Q4_K buy? Same SHAPE, dequant-in-loop vs f16 weights.
///
/// Our Q4_K mm GEMM saturates ~8 TFLOPS (~38% of this box's f32 peak) while llama.cpp's
/// end-to-end implies ~64%. Traffic is only ~9 GB/s so it is compute-bound, and the inner loop
/// still decodes Q4_K per output tile. The f16 path (built for Q6_K) reads pre-dequantized
/// weights with identical tiling, so running BOTH at one shape isolates exactly what the
/// dequant costs — before spending ~6 GB of RAM on a Q4_K f16 cache to remove it.
#[test]
#[ignore]
fn q4k_dequant_in_loop_vs_f16_weights() {
    println!("\nSame shape, dequant-in-loop (Q4_K) vs pre-dequantized (f16 via Q6_K path)\n");
    let d = MetalDispatcher::new().expect("dispatcher");
    for (name, d_in, d_out) in [
        ("ffn_gate 2560->9728", 2560usize, 9728usize),
        ("attn_q   2560->4096", 2560, 4096),
    ] {
        let w4 = synth_q4_k(d_out, d_in);
        let w6 = synth_q6_k(d_out, d_in);
        for &rows in &[1024usize] {
            let x: Vec<f32> = (0..rows * d_in)
                .map(|i| ((i % 97) as f32 * 0.01) - 0.5)
                .collect();
            let gflop = 2.0 * rows as f64 * d_in as f64 * d_out as f64 / 1e9;
            for (label, w, tt) in [
                (
                    "Q4_K dequant-in-loop",
                    &w4,
                    ds4_engine::gguf::GgmlType::Q4_K,
                ),
                (
                    "f16 pre-dequantized ",
                    &w6,
                    ds4_engine::gguf::GgmlType::Q6_K,
                ),
            ] {
                std::env::remove_var("DS4_QWEN_Q6_MMA");
                std::env::remove_var("DS4_QWEN_Q6_F16");
                {
                    let s = d.batch_scope();
                    let xb = d.resident_f32(&x);
                    let o = s
                        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, tt)
                        .unwrap();
                    let _ = s.flush_and_read(&o);
                }
                let (n, iters) = (8usize, 3usize);
                let t0 = Instant::now();
                for _ in 0..iters {
                    let s = d.batch_scope();
                    let xb = d.resident_f32(&x);
                    let mut last = None;
                    for _ in 0..n {
                        last = Some(
                            s.encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, tt)
                                .unwrap(),
                        );
                    }
                    let _ = s.flush_and_read(last.as_ref().unwrap());
                }
                let dt = t0.elapsed().as_secs_f64() / (iters * n) as f64;
                println!(
                    "  {name} rows={rows}  {label}  {:7.3} ms  {:7.0} GFLOP/s",
                    dt * 1e3,
                    gflop / dt
                );
            }
            println!();
        }
    }
}
