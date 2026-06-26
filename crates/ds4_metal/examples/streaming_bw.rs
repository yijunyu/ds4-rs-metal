//! Candidate #1: does the Q4_K matvec hold its isolated ~219 GB/s when streaming
//! DISTINCT weight tensors back-to-back (the real decode pattern — every weight
//! touched once per token, no reuse), or collapse toward the assembled decode's
//! ~82 GB/s?
//!
//! The existing microbench repeats ONE weight 64× (stays cache-hot → measures
//! resident bandwidth). This one allocates a full model's worth of distinct Q4_K
//! weights (≈2.5 GB, the Qwen3-4B per-layer proj+FFN shapes × 36 layers) and
//! streams the whole set once in a tight matvec loop — cold, no reuse. If GB/s
//! here ≈ 219, the decode loss is NOT weight-streaming (it's rms/attn/overhead
//! between matvecs). If GB/s here ≈ 82, the loss IS streaming distinct cold
//! weights, and the isolated 219 was a cache-resident artifact.
//!
//! Run: DS4_STREAM_LAYERS=36 cargo run --release --example streaming_bw -p ds4_metal

use ds4_metal::MetalDispatcher;
use std::time::Instant;

// block_q4_K: 144 B per 256 weights.
fn rand_q4_k(d_in: usize, d_out: usize, seed: u32) -> Vec<u8> {
    let nb = d_in / 256;
    let row_bytes = nb * 144;
    let mut w = vec![0u8; d_out * row_bytes];
    let mut s = seed | 1;
    for b in w.iter_mut() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        *b = (s & 0xFF) as u8;
    }
    w
}

fn main() -> anyhow::Result<()> {
    let d = MetalDispatcher::new()?;
    let layers: usize = std::env::var("DS4_STREAM_LAYERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(36);

    // Qwen3-4B dims.
    let hidden = 2560usize;
    let inter = 9728usize;
    let nh = 32usize;
    let nkv = 8usize;
    let dh = 128usize;
    let qrow = nh * dh; // 4096
    let kv_row = nkv * dh; // 1024

    // Per-layer weight tensors, exactly the decode's matvec set:
    // q(hidden→qrow), k(hidden→kv_row), v(hidden→kv_row), o(qrow→hidden),
    // gate(hidden→inter), up(hidden→inter), down(inter→hidden).
    // (d_in, d_out) with d_in a multiple of 256.
    let shapes: [(usize, usize); 7] = [
        (hidden, qrow),
        (hidden, kv_row),
        (hidden, kv_row),
        (qrow, hidden),
        (hidden, inter),
        (hidden, inter),
        (inter, hidden),
    ];

    // Build `layers` distinct copies of each shape (distinct bytes → no dedup /
    // no cache reuse across layers), mirroring the real model's 36 layers.
    eprintln!(
        "building {} layers × {} matvecs of distinct Q4_K weights...",
        layers,
        shapes.len()
    );
    let mut weights: Vec<(Vec<u8>, Vec<f32>, usize)> = Vec::new();
    let mut total_bytes = 0usize;
    for l in 0..layers {
        for (i, &(d_in, d_out)) in shapes.iter().enumerate() {
            let seed = 0x9E3779B9u32
                .wrapping_mul((l as u32).wrapping_add(1))
                .wrapping_add(i as u32 * 0x85EBCA77);
            let w = rand_q4_k(d_in, d_out, seed);
            total_bytes += w.len();
            let x: Vec<f32> = (0..d_in).map(|k| ((k as f32) * 0.013).sin()).collect();
            weights.push((w, x, d_out));
        }
    }
    let total_mb = total_bytes as f64 / 1e6;
    eprintln!(
        "total distinct weight bytes = {:.1} MB across {} matvecs",
        total_mb,
        weights.len()
    );

    // Warm once (compile pipeline, first-touch pages), then time streaming ALL
    // distinct weights once per rep — the decode's "every weight once" pattern.
    let warm = &weights[0];
    let _ = d.glm_matvec_q4_k(&warm.0, &warm.1, warm.2)?;

    let reps: usize = std::env::var("DS4_STREAM_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let mut best_gbps = 0.0f64;
    let mut best_ms = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        for (w, x, d_out) in &weights {
            let _ = d.glm_matvec_q4_k(w, x, *d_out)?;
        }
        let secs = t0.elapsed().as_secs_f64();
        let gbps = total_bytes as f64 / secs / 1e9;
        if gbps > best_gbps {
            best_gbps = gbps;
            best_ms = secs * 1e3;
        }
    }

    let peak = 800.0;
    eprintln!(
        "\n=== streaming {} distinct Q4_K weights ({:.1} MB), best of {} ===",
        weights.len(),
        total_mb,
        reps
    );
    eprintln!(
        "  {:.2} ms/pass   {:.1} GB/s   ({:.0}% of ~{} GB/s peak)",
        best_ms,
        best_gbps,
        best_gbps / peak * 100.0,
        peak
    );
    eprintln!(
        "  reference: isolated single-weight repeat = ~219 GB/s; assembled decode = ~82 GB/s"
    );
    println!("{best_gbps:.1}");
    Ok(())
}
