//! Discriminate: does our matvec run slower DISPATCHED-IN-SEQUENCE than one-at-a-time?
//! Sum single-dispatch GPU-busy over the EXACT Qwen3-4B decode matvec shapes (36 layers),
//! measured ONE SHAPE AT A TIME (each its own cb). Compare to the 24,236us matvec-only
//! GPU-busy measured inside the real decode (DS4_STRIP_NONMATVEC=1).
//!
//! If sum(one-at-a-time) ~= 24,236  -> no in-context penalty; matvecs are just slow (kernel).
//! If sum(one-at-a-time) <<  24,236 -> real in-context/sequencing penalty (hypothesis A).
//! Also prints per-shape GB/s so we can see WHICH shapes underfill the GPU (occupancy).
//!
//! Run: cargo run --release --example matvec_incontext_probe -p ds4_metal

use ds4_metal::MetalDispatcher;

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
    let (hidden, nh, nkv, dh, inter, layers) =
        (2560usize, 32usize, 8usize, 128usize, 9728usize, 36usize);
    let shapes: [(&str, usize, usize); 7] = [
        ("q", hidden, nh * dh),
        ("k", hidden, nkv * dh),
        ("v", hidden, nkv * dh),
        ("o", nh * dh, hidden),
        ("gate", hidden, inter),
        ("up", hidden, inter),
        ("down", inter, hidden),
    ];

    // one distinct weight per (layer, shape) = exactly what the decode streams
    let mut per_shape_us = [0.0f64; 7];
    let mut per_shape_bytes = [0usize; 7];
    // warm the pipeline
    {
        let w = rand_q4_k(hidden, nh * dh, 1);
        let x: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.01).sin()).collect();
        let _ = d.bench_q4k_r_distinct_gpu(&[w], &x, nh * dh)?;
    }

    // For each shape: measure each of the 36 layers' weight as its OWN single-dispatch cb,
    // take best-of-3 per instance to remove scheduler noise, sum.
    for (si, &(name, di, dou)) in shapes.iter().enumerate() {
        let x: Vec<f32> = (0..di).map(|k| (k as f32 * 0.013).sin()).collect();
        for l in 0..layers {
            let w = rand_q4_k(
                di,
                dou,
                0x1234u32
                    .wrapping_mul(l as u32 + 1)
                    .wrapping_add(si as u32 * 7 + name.len() as u32),
            );
            per_shape_bytes[si] += w.len();
            let ws = [w];
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                best = best.min(d.bench_q4k_r_distinct_gpu(&ws, &x, dou)?);
            }
            per_shape_us[si] += best * 1e6;
        }
    }

    let mut total_us = 0.0;
    let mut total_bytes = 0usize;
    eprintln!(
        "=== single-dispatch (one-at-a-time) GPU-busy over Qwen3-4B decode matvec shapes ==="
    );
    eprintln!(
        "{:<6} {:>10} {:>12} {:>10}",
        "shape", "us(36L)", "GB", "GB/s"
    );
    for (si, &(name, _, _)) in shapes.iter().enumerate() {
        let gb = per_shape_bytes[si] as f64 / 1e9;
        let bw = gb / (per_shape_us[si] / 1e6);
        eprintln!(
            "{:<6} {:>10.0} {:>12.3} {:>10.0}",
            name, per_shape_us[si], gb, bw
        );
        total_us += per_shape_us[si];
        total_bytes += per_shape_bytes[si];
    }
    let gb = total_bytes as f64 / 1e9;
    eprintln!("---");
    eprintln!(
        "SUM one-at-a-time : {:.0} us/token   ({:.2} GB, {:.0} GB/s)",
        total_us,
        gb,
        gb / (total_us / 1e6)
    );
    eprintln!("MEASURED in-decode: 24236 us/token (DS4_STRIP_NONMATVEC, same shapes, interleaved)");
    eprintln!("=> if these are close, NO in-context penalty (slow kernel); if in-decode >> sum, sequencing penalty.");
    Ok(())
}
