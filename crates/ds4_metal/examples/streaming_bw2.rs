//! Candidate #1 (corrected): stream DISTINCT Q4_K weights back-to-back in ONE
//! command buffer (the real decode's structure — all matvecs deferred into a
//! single cb, one commit+wait), and measure aggregate streaming bandwidth.
//!
//! The first cut used the per-op `glm_matvec_q4_k` which commits+waits PER call
//! (252 round-trips → measured 24 GB/s = dispatch latency, not bandwidth). This
//! uses `scope.encode_glm_matvec_qk` (deferred) so all 252 matvecs pack into one
//! cb, exactly like `qwen2_decode_step_fast_kv`. That isolates streaming bandwidth
//! for distinct cold weights — the number the real decode is actually bound by.
//!
//! Run: DS4_STREAM_LAYERS=36 cargo run --release --example streaming_bw2 -p ds4_metal

use ds4_engine::gguf::GgmlType;
use ds4_metal::MetalDispatcher;
use std::time::Instant;

fn rand_q4_k(d_in: usize, d_out: usize, seed: u32) -> Vec<u8> {
    let nb = d_in / 256;
    let mut w = vec![0u8; d_out * nb * 144];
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

    let hidden = 2560usize;
    let inter = 9728usize;
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let qrow = nh * dh;
    let kv_row = nkv * dh;
    let shapes: [(usize, usize); 7] = [
        (hidden, qrow),
        (hidden, kv_row),
        (hidden, kv_row),
        (qrow, hidden),
        (hidden, inter),
        (hidden, inter),
        (inter, hidden),
    ];

    eprintln!(
        "building {} layers × {} distinct Q4_K matvecs...",
        layers,
        shapes.len()
    );
    let mut weights: Vec<(Vec<u8>, ds4_metal::deferred::DeferredBuf, usize)> = Vec::new();
    let mut total_bytes = 0usize;
    for l in 0..layers {
        for (i, &(d_in, d_out)) in shapes.iter().enumerate() {
            let seed = 0x9E3779B9u32
                .wrapping_mul((l as u32) + 1)
                .wrapping_add(i as u32 * 0x85EBCA77);
            let w = rand_q4_k(d_in, d_out, seed);
            total_bytes += w.len();
            let x: Vec<f32> = (0..d_in).map(|k| ((k as f32) * 0.013).sin()).collect();
            let xr = d.resident_f32(&x); // resident input, reused across reps
            weights.push((w, xr, d_out));
        }
    }
    let total_mb = total_bytes as f64 / 1e6;
    eprintln!(
        "total distinct weight bytes = {:.1} MB across {} matvecs (ONE cb/pass)",
        total_mb,
        weights.len()
    );

    let reps: usize = std::env::var("DS4_STREAM_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let mode = std::env::var("DS4_STREAM_MODE").unwrap_or_else(|_| "fresh".into());
    eprintln!("mode = {mode}  (fresh|accum|chain)");
    // A shared residual buffer sized to the largest d_out, for accum mode.
    let max_dout = shapes.iter().map(|&(_, o)| o).max().unwrap();
    let resid = d.resident_f32(&vec![0.0f32; max_dout]);

    // Warm: one full pass (fresh mode) to compile pipeline + first-touch weight pages.
    {
        let scope = d.batch_scope();
        let mut outs = Vec::new();
        for (w, xr, d_out) in &weights {
            outs.push(scope.encode_glm_matvec_qk(w, xr, *d_out, GgmlType::Q4_K)?);
        }
        let refs: Vec<&_> = outs.iter().collect();
        let _ = scope.flush_and_read_multi(&refs);
    }

    let mut best_gbps = 0.0f64;
    let mut best_ms = f64::INFINITY;
    let mut all: Vec<f64> = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let scope = d.batch_scope();
        let mut outs = Vec::new();
        if mode == "concurrent" {
            // Group into triples, one concurrent encoder each (decode QKV/gate-up path).
            for chunk in weights.chunks(3) {
                let jobs: Vec<(&[u8], &_, usize, GgmlType, Option<&_>)> = chunk
                    .iter()
                    .map(|(w, xr, d_out)| (w.as_slice(), xr, *d_out, GgmlType::Q4_K, None))
                    .collect();
                let mut r = scope.encode_glm_matvec_qk_concurrent(&jobs)?;
                outs.append(&mut r);
            }
            let refs: Vec<&_> = outs.iter().collect();
            let _ = scope.flush_and_read_multi(&refs);
            let secs = t0.elapsed().as_secs_f64();
            let gbps = total_bytes as f64 / secs / 1e9;
            all.push(gbps);
            if gbps > best_gbps {
                best_gbps = gbps;
                best_ms = secs * 1e3;
            }
            continue;
        }
        for (w, xr, d_out) in &weights {
            let out = match mode.as_str() {
                // decode o-proj/down: accumulate into ONE shared residual (read+write same buf).
                "accum" => scope.encode_glm_matvec_qk_fused(
                    w,
                    xr,
                    *d_out,
                    GgmlType::Q4_K,
                    None,
                    Some(&resid),
                )?,
                // full RAW chain: each matvec reads the prior output (serialized).
                "chain" => {
                    let x_in = outs.last().unwrap_or(xr);
                    // x_in may have a different length than d_in; only valid when shapes
                    // align, so fall back to xr when they don't.
                    let use_prev = x_in.len() == xr.len();
                    let src = if use_prev { x_in } else { xr };
                    scope.encode_glm_matvec_qk(w, src, *d_out, GgmlType::Q4_K)?
                }
                // clean fresh-output streaming ceiling.
                _ => scope.encode_glm_matvec_qk(w, xr, *d_out, GgmlType::Q4_K)?,
            };
            outs.push(out);
        }
        let refs: Vec<&_> = outs.iter().collect();
        let _ = scope.flush_and_read_multi(&refs); // ONE commit+wait for the whole pass
        let secs = t0.elapsed().as_secs_f64();
        let gbps = total_bytes as f64 / secs / 1e9;
        all.push(gbps);
        if gbps > best_gbps {
            best_gbps = gbps;
            best_ms = secs * 1e3;
        }
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = all[all.len() / 2];
    eprintln!(
        "  median = {:.1} GB/s   (best {:.1}, worst {:.1})",
        median, best_gbps, all[0]
    );

    let peak = 800.0;
    eprintln!(
        "\n=== streaming {} distinct Q4_K weights ({:.1} MB) in ONE cb, best of {} ===",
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
    eprintln!("  reference: isolated single-weight repeat ~219 GB/s; assembled decode ~82 GB/s; llama.cpp ~290 GB/s");
    println!("{best_gbps:.1}");
    Ok(())
}
