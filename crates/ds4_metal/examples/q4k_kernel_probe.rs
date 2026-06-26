//! Correctness + bandwidth probe for the faithful llama.cpp mul_mv_q4_K port
//! vs our WIDE kernel. First: does the port produce the same matvec (max abs err)?
//! Then: streaming bandwidth of each on distinct cold weights (the 169->290 test).
//!
//! Run: cargo run --release --example q4k_kernel_probe -p ds4_metal

use ds4_metal::MetalDispatcher;
use std::time::Instant;

/// CPU reference: dequant Q4_K + dot. block_q4_K = d(f16) dmin(f16) scales[12] qs[128].
fn cpu_q4k_matvec(w: &[u8], x: &[f32], d_in: usize, d_out: usize) -> Vec<f32> {
    let nb = d_in / 256;
    let mut out = vec![0.0f32; d_out];
    for r in 0..d_out {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &w[(r * nb + b) * 144..];
            let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = half_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            for isb in 0..8usize {
                let (sc, mn) = if isb < 4 {
                    (scales[isb] & 63, scales[isb + 4] & 63)
                } else {
                    (
                        (scales[isb + 4] & 0xF) | ((scales[isb - 4] >> 6) << 4),
                        (scales[isb + 4] >> 4) | ((scales[isb] >> 6) << 4),
                    )
                };
                let dl = d * sc as f32;
                let ml = dmin * mn as f32;
                let q = &qs[(isb / 2) * 32..];
                let hi = isb & 1;
                let base = b * 256 + isb * 32;
                for k in 0..32usize {
                    let nib = if hi == 0 {
                        (q[k] & 0xF) as u32
                    } else {
                        (q[k] >> 4) as u32
                    };
                    acc += (dl * nib as f32 - ml) * x[base + k];
                }
            }
        }
        out[r] = acc;
    }
    out
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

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

    // 1. Correctness: WIDE (reference) vs llama-port on a few shapes.
    eprintln!("=== correctness: WIDE vs llama-port ===");
    for &(d_in, d_out) in &[
        (2560usize, 4096usize),
        (2560, 9728),
        (9728, 2560),
        (1024, 512),
    ] {
        let w = rand_q4_k(d_in, d_out, 0xABCD ^ (d_out as u32));
        let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.017).sin()).collect();
        let a = d.glm_matvec_q4_k(&w, &x, d_out)?; // WIDE
        let b = d.glm_matvec_q4_k_llama(&w, &x, d_out)?; // llama port
        let c = cpu_q4k_matvec(&w, &x, d_in, d_out); // CPU reference
        let mut wide_cpu = 0.0f32;
        let mut llama_cpu = 0.0f32;
        for i in 0..d_out {
            wide_cpu = wide_cpu.max((a[i] - c[i]).abs() / c[i].abs().max(1e-3));
            llama_cpu = llama_cpu.max((b[i] - c[i]).abs() / c[i].abs().max(1e-3));
        }
        eprintln!("    vs CPU: WIDE rel={wide_cpu:.3e}  llama rel={llama_cpu:.3e}");
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for i in 0..d_out {
            let e = (a[i] - b[i]).abs();
            if e > max_abs {
                max_abs = e;
            }
            let denom = a[i].abs().max(1e-6);
            let r = e / denom;
            if r > max_rel {
                max_rel = r;
            }
        }
        eprintln!("  [{d_in}->{d_out}] max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    }

    // 2. Bandwidth: stream 36 layers of distinct weights, per-op path (both commit/call).
    eprintln!("\n=== bandwidth (per-call; relative compare) ===");
    let hidden = 2560usize;
    let inter = 9728usize;
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let (qrow, kv_row) = (nh * dh, nkv * dh);
    let shapes: [(usize, usize); 7] = [
        (hidden, qrow),
        (hidden, kv_row),
        (hidden, kv_row),
        (qrow, hidden),
        (hidden, inter),
        (hidden, inter),
        (inter, hidden),
    ];
    let layers = 36usize;
    let mut ws: Vec<(Vec<u8>, Vec<f32>, usize)> = Vec::new();
    let mut total_bytes = 0usize;
    for l in 0..layers {
        for (i, &(di, dou)) in shapes.iter().enumerate() {
            let w = rand_q4_k(
                di,
                dou,
                0x1234u32
                    .wrapping_mul((l as u32) + 1)
                    .wrapping_add(i as u32 * 7),
            );
            total_bytes += w.len();
            let x: Vec<f32> = (0..di).map(|k| ((k as f32) * 0.013).sin()).collect();
            ws.push((w, x, dou));
        }
    }
    // warm
    for (w, x, o) in &ws {
        let _ = d.glm_matvec_q4_k(w, x, *o)?;
    }
    for (w, x, o) in &ws {
        let _ = d.glm_matvec_q4_k_llama(w, x, *o)?;
    }

    let reps = 8;
    let mut best_wide = f64::INFINITY;
    let mut best_llama = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        for (w, x, o) in &ws {
            let _ = d.glm_matvec_q4_k(w, x, *o)?;
        }
        best_wide = best_wide.min(t.elapsed().as_secs_f64());
        let t = Instant::now();
        for (w, x, o) in &ws {
            let _ = d.glm_matvec_q4_k_llama(w, x, *o)?;
        }
        best_llama = best_llama.min(t.elapsed().as_secs_f64());
    }
    let gb = total_bytes as f64 / 1e9;
    eprintln!(
        "  WIDE : {:.1} GB/s ({:.1} ms)",
        gb / best_wide,
        best_wide * 1e3
    );
    eprintln!(
        "  llama: {:.1} GB/s ({:.1} ms)",
        gb / best_llama,
        best_llama * 1e3
    );
    eprintln!("  (per-call path adds commit latency to both equally; ratio is the signal)");
    // 3. EXACT llama.cpp perf shape (m=4096 out, k=14336 in), same-weight warm repeat
    //    (matches test-backend-ops methodology) -> directly comparable to its 394.6 GB/s.
    eprintln!("\n=== exact llama shape m=4096 k=14336, warm same-weight repeat ===");
    {
        let (d_in, d_out) = (14336usize, 4096usize);
        let w = rand_q4_k(d_in, d_out, 0xEE);
        let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.01).sin()).collect();
        let wb = w.len() as f64;
        // warm
        for _ in 0..50 {
            let _ = d.glm_matvec_q4_k(&w, &x, d_out)?;
        }
        for _ in 0..50 {
            let _ = d.glm_matvec_q4_k_llama(&w, &x, d_out)?;
        }
        let n = 2000;
        let t = Instant::now();
        for _ in 0..n {
            let _ = d.glm_matvec_q4_k(&w, &x, d_out)?;
        }
        let wide_us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
        let t = Instant::now();
        for _ in 0..n {
            let _ = d.glm_matvec_q4_k_llama(&w, &x, d_out)?;
        }
        let llama_us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
        eprintln!(
            "  WIDE  : {:.2} us/run -> {:.1} GB/s",
            wide_us,
            wb / (wide_us * 1e-6) / 1e9
        );
        eprintln!(
            "  port  : {:.2} us/run -> {:.1} GB/s",
            llama_us,
            wb / (llama_us * 1e-6) / 1e9
        );
        eprintln!("  llama.cpp (test-backend-ops perf, same shape): 83.71 us -> 394.6 GB/s");
    }

    // 4. AMORTIZED (single-cb, N dispatches, one commit) — matches test-backend-ops.
    //    This is the fair kernel-vs-kernel number (no per-call commit tax).
    eprintln!("\n=== AMORTIZED single-cb (m=4096 k=14336), matches test-backend-ops ===");
    {
        let (d_in, d_out) = (14336usize, 4096usize);
        let w = rand_q4_k(d_in, d_out, 0xEE);
        let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.01).sin()).collect();
        let wb = w.len() as f64;
        let reps = 2000usize;
        // warm
        let _ = d.bench_q4k_wide_amortized(&w, &x, d_out, 50)?;
        let _ = d.bench_q4k_llama_amortized(&w, &x, d_out, 50)?;
        let mut best_wide = f64::INFINITY;
        let mut best_llama = f64::INFINITY;
        for _ in 0..5 {
            best_wide = best_wide.min(d.bench_q4k_wide_amortized(&w, &x, d_out, reps)?);
            best_llama = best_llama.min(d.bench_q4k_llama_amortized(&w, &x, d_out, reps)?);
        }
        let wide_us = best_wide / reps as f64 * 1e6;
        let llama_us = best_llama / reps as f64 * 1e6;
        eprintln!(
            "  WIDE  amortized: {:.2} us/disp -> {:.1} GB/s",
            wide_us,
            wb / (wide_us * 1e-6) / 1e9
        );
        let mut best_r = f64::INFINITY;
        let _ = d.bench_q4k_r_amortized(&w, &x, d_out, 50)?;
        for _ in 0..5 {
            best_r = best_r.min(d.bench_q4k_r_amortized(&w, &x, d_out, reps)?);
        }
        let r_us = best_r / reps as f64 * 1e6;
        eprintln!(
            "  _r    amortized: {:.2} us/disp -> {:.1} GB/s (CURRENT decode kernel d_in>=2048)",
            r_us,
            wb / (r_us * 1e-6) / 1e9
        );
        eprintln!(
            "  port  amortized: {:.2} us/disp -> {:.1} GB/s",
            llama_us,
            wb / (llama_us * 1e-6) / 1e9
        );
        eprintln!("  llama.cpp target: 83.71 us -> 394.6 GB/s");
    }
    // 5. DISTINCT-weight streaming GPU-busy (the decode's cold pattern): N distinct
    //    weights, one dispatch each, one cb. vs SAME-weight-repeated (cache-warm).
    eprintln!("\n=== distinct vs repeated weight streaming (GPU-busy) ===");
    {
        let (d_in, d_out) = (14336usize, 4096usize);
        let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.01).sin()).collect();
        let one = rand_q4_k(d_in, d_out, 0xEE);
        let wb = one.len() as f64;
        // N distinct weights totaling well past cache (each 33MB, 60 = ~2GB like a token).
        let n = 60usize;
        let ws: Vec<Vec<u8>> = (0..n)
            .map(|i| rand_q4_k(d_in, d_out, 0x1000 + i as u32))
            .collect();
        // repeated (same weight n times)
        let rep: Vec<Vec<u8>> = (0..n).map(|_| one.clone()).collect();
        let _ = d.bench_q4k_r_distinct_gpu(&rep, &x, d_out)?; // warm
        let mut best_rep = f64::INFINITY;
        let mut best_dist = f64::INFINITY;
        for _ in 0..4 {
            best_rep = best_rep.min(d.bench_q4k_r_distinct_gpu(&rep, &x, d_out)?);
            best_dist = best_dist.min(d.bench_q4k_r_distinct_gpu(&ws, &x, d_out)?);
        }
        let tot = wb * n as f64;
        eprintln!(
            "  repeated (1 weight x{}, cache-warm): {:.0} us GPU -> {:.0} GB/s",
            n,
            best_rep * 1e6,
            tot / best_rep / 1e9
        );
        eprintln!(
            "  distinct ({} weights, ~2GB cold):    {:.0} us GPU -> {:.0} GB/s",
            n,
            best_dist * 1e6,
            tot / best_dist / 1e9
        );
        eprintln!("  (decode assembled matvec = 84 GB/s; if distinct ~= 84, cache is the answer)");
    }

    // 6. Per-shape GPU-busy bandwidth for the REAL decode shapes (find the slow ones).
    eprintln!("\n=== per-shape GPU-busy (real decode shapes, distinct weights) ===");
    {
        let shapes: [(usize, usize, &str); 7] = [
            (2560, 4096, "q"),
            (2560, 1024, "k"),
            (2560, 1024, "v"),
            (4096, 2560, "o"),
            (2560, 9728, "gate"),
            (2560, 9728, "up"),
            (9728, 2560, "down"),
        ];
        for (d_in, d_out, name) in shapes {
            let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.01).sin()).collect();
            let n = 60usize;
            let ws: Vec<Vec<u8>> = (0..n)
                .map(|i| rand_q4_k(d_in, d_out, 0x2000 + i as u32))
                .collect();
            let wb = ws[0].len() as f64;
            let _ = d.bench_q4k_r_distinct_gpu(&ws, &x, d_out)?;
            let mut best = f64::INFINITY;
            for _ in 0..4 {
                best = best.min(d.bench_q4k_r_distinct_gpu(&ws, &x, d_out)?);
            }
            let tot = wb * n as f64;
            eprintln!(
                "  {:5} {}->{}: {:.1} MB/mv, {:.0} us/mv -> {:.0} GB/s",
                name,
                d_in,
                d_out,
                wb / 1e6,
                best / n as f64 * 1e6,
                tot / best / 1e9
            );
        }
    }
    // 7. SINGLE-dispatch GPU-busy per shape (one matvec, one cb — no back-to-back overlap).
    //    This is the REAL per-dispatch floor the sequential decode pays, vs the
    //    back-to-back amortized number (section 6) which overlaps 60 identical dispatches.
    eprintln!("\n=== single-dispatch GPU-busy (real decode per-op cost) ===");
    {
        let shapes: [(usize, usize, &str); 7] = [
            (2560, 4096, "q"),
            (2560, 1024, "k"),
            (2560, 1024, "v"),
            (4096, 2560, "o"),
            (2560, 9728, "gate"),
            (2560, 9728, "up"),
            (9728, 2560, "down"),
        ];
        let mut total_single = 0.0f64;
        for (d_in, d_out, name) in shapes {
            let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.01).sin()).collect();
            let w = rand_q4_k(d_in, d_out, 0x3000);
            let wv = vec![w.clone()]; // ONE dispatch
            let _ = d.bench_q4k_r_distinct_gpu(&wv, &x, d_out)?;
            let mut best = f64::INFINITY;
            for _ in 0..8 {
                best = best.min(d.bench_q4k_r_distinct_gpu(&wv, &x, d_out)?);
            }
            total_single += best;
            eprintln!(
                "  {:5} {}->{}: {:.1} MB, single {:.0} us -> {:.0} GB/s",
                name,
                d_in,
                d_out,
                w.len() as f64 / 1e6,
                best * 1e6,
                w.len() as f64 / best / 1e9
            );
        }
        eprintln!("  SUM single-dispatch/layer = {:.0} us; x36 layers = {:.1} ms (measured matvec-only decode = 24.2 ms)",
            total_single*1e6, total_single*36.0*1e3);
    }
    // 8. accum (read-modify-write x) vs plain — is the o/down accum the 2x?
    eprintln!("\n=== accum (RMW x) vs plain, per shape ===");
    {
        for (d_in, d_out, name) in [(4096usize, 2560usize, "o"), (9728, 2560, "down")] {
            let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.01).sin()).collect();
            let ws: Vec<Vec<u8>> = (0..30)
                .map(|i| rand_q4_k(d_in, d_out, 0x4000 + i as u32))
                .collect();
            let wb = ws[0].len() as f64 * 30.0;
            let _ = d.bench_q4k_r_distinct_gpu_accum(&ws, &x, d_out, false)?;
            let mut plain = f64::INFINITY;
            let mut acc = f64::INFINITY;
            for _ in 0..4 {
                plain = plain.min(d.bench_q4k_r_distinct_gpu_accum(&ws, &x, d_out, false)?);
                acc = acc.min(d.bench_q4k_r_distinct_gpu_accum(&ws, &x, d_out, true)?);
            }
            eprintln!(
                "  {}: plain {:.0} GB/s | accum {:.0} GB/s ({:.0}%)",
                name,
                wb / plain / 1e9,
                wb / acc / 1e9,
                (wb / acc) / (wb / plain) * 100.0
            );
        }
    }
    Ok(())
}
