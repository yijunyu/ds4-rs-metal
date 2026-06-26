#![cfg(target_os = "macos")]
//! Q4/Q8 matvec occupancy sweep at the kernel level, with dispersion reported.
//!
//! Follows the `q8_matvec_bandwidth_bench` methodology that found the +7.5% q8 nsg win,
//! and adds what its siblings omit: a spread per config.
//!
//! The f16 end-to-end sweep taught this the hard way. It ranked 20 configs on 3 samples
//! each and produced a 1.8% "win" that vanished on re-measurement -- run-to-run noise was
//! 0.85% while configs differed by 0.42%. A mean with no dispersion cannot tell those two
//! situations apart, so every config here reports median, min-max and a coefficient of
//! variation, and a delta inside the noise is labelled as such instead of ranked.
//!
//! Run with:
//!   DS4_BENCH_Q4Q8=1 cargo test --release -p ds4_metal \
//!       --test q4q8_geometry_bench -- --nocapture

use ds4_metal::MetalDispatcher;
use std::time::Instant;

/// Deterministic q8_0 blocks: 34 bytes per 32 weights (f16 scale + 32 i8).
fn rand_q8_0(d_in: usize, d_out: usize, seed: u32) -> Vec<u8> {
    let nb = d_in / 32;
    let row = nb * 34;
    let mut w = vec![0u8; d_out * row];
    let mut rng = seed;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };
    for r in 0..d_out {
        for b in 0..nb {
            let off = r * row + b * 34;
            w[off + 1] = 0x3C; // half 1.0
            for i in 0..32 {
                w[off + 2 + i] = (((next() & 0x3f) as i32 - 32) as i8) as u8;
            }
        }
    }
    w
}

/// Approximate DRAM bandwidth peak, GB/s, for the machines this bench runs on.
///
/// Used only as a SANITY CHECK: a config reporting above peak is measuring cache, not
/// memory, and its ranking cannot be trusted. Returns None for an unrecognised device, in
/// which case the check is skipped rather than guessed at.
fn peak_gbs(device_name: &str) -> Option<f64> {
    if let Ok(v) = std::env::var("DS4_BENCH_PEAK_GBS") {
        if let Ok(p) = v.parse::<f64>() {
            return Some(p);
        }
    }
    // Order matters: "M1 Ultra" must be tested before the bare "M1" families.
    const TABLE: &[(&str, f64)] = &[
        ("M1 Ultra", 800.0),
        ("M1 Max", 400.0),
        ("M1 Pro", 200.0),
        ("M2 Ultra", 800.0),
        ("M2 Max", 400.0),
        ("M3 Max", 400.0),
        ("M4 Max", 546.0),
        ("M4 Pro", 273.0),
        ("M4", 120.0),
        ("M3", 100.0),
        ("M2", 100.0),
        ("M1", 68.0),
    ];
    TABLE
        .iter()
        .find(|(k, _)| device_name.contains(k))
        .map(|(_, v)| *v)
}

struct Stat {
    median_us: f64,
    min_us: f64,
    max_us: f64,
    cv_pct: f64,
    gbps: f64,
}

/// Time `run` repeatedly and report dispersion, not just a mean.
fn timed<F: Fn()>(run: F, n: usize, weight_bytes: usize, reps: usize) -> Stat {
    run();
    run(); // warmup: pipeline build + first-touch residency
    let mut s = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        run();
        s.push(t0.elapsed().as_secs_f64());
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = s[s.len() / 2];
    let mean: f64 = s.iter().sum::<f64>() / s.len() as f64;
    let var = s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / s.len() as f64;
    Stat {
        median_us: median / n as f64 * 1e6,
        min_us: s[0] / n as f64 * 1e6,
        max_us: s[s.len() - 1] / n as f64 * 1e6,
        cv_pct: var.sqrt() / mean * 100.0,
        gbps: (weight_bytes as f64 * n as f64) / median / 1e9,
    }
}

#[test]
fn q4q8_geometry_sweep() {
    if std::env::var("DS4_BENCH_Q4Q8").ok().as_deref() != Some("1") {
        eprintln!("skipped: set DS4_BENCH_Q4Q8=1 to run");
        return;
    }
    let disp = match MetalDispatcher::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip: MetalDispatcher::new failed: {e}");
            return;
        }
    };

    // Qwen3-4B decode shapes; d_in is the reduction extent that nsg/nxpsg divide.
    let shapes: &[(usize, usize, &str)] = &[
        (2560, 2560, "attn proj"),
        (2560, 9728, "mlp gate/up"),
        (9728, 2560, "mlp down"),
    ];
    // Sweep past the inherited clamp of 8: the f16 sweep ran nsg=16 cleanly, so that
    // bound is convention carried from CUDA, not a hardware limit.
    let nsgs = [1i16, 2, 4, 8, 16];
    let nxpsgs = [4i16, 8, 16, 32];
    // Dispatch PAIRS per timed run. Each pair consumes two distinct weight buffers and
    // every buffer must be cold, so this directly sets the working-set size: 2*n buffers.
    // Kept small deliberately -- 16 pairs of 26.5 MB is already ~850 MB of cold weights,
    // and more warm dispatches would only re-measure cache.
    let n = 16usize;

    // The engine keeps `device` pub(crate), and this check does not warrant widening
    // that API: the default device is the same one the dispatcher opened.
    let dev_name = metal::Device::system_default()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|| "unknown".into());
    let peak = peak_gbs(&dev_name);
    match peak {
        Some(p) => eprintln!("device: {dev_name}  (assumed peak {p:.0} GB/s)"),
        None => eprintln!("device: {dev_name}  (peak unknown -- roofline check disabled)"),
    }

    // Working-set floor, in MB. Must comfortably exceed the GPU last-level cache or the
    // bench times cache reads: Apple does not expose SLC size via sysctl (M1 Ultra ~96 MB,
    // M4 ~8 MB), so this is a configurable floor with a deliberately large default rather
    // than a probed value. DS4_BENCH_WORKING_SET_MB overrides.
    let ws_floor_mb: usize = std::env::var("DS4_BENCH_WORKING_SET_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);

    for &(d_in, d_out, label) in shapes {
        // A ROTATING SET of distinct weight buffers. One buffer reused across dispatches
        // is served from cache after the first pass; walking `n_bufs` of them keeps every
        // read cold, which is the regime real decode runs in (weights streamed once per
        // token). Each carries a different seed so they cannot be coalesced.
        let one = rand_q8_0(d_in, d_out, 0x51A9);
        let bytes_each = one.len();
        // Two constraints, take the larger:
        //   (a) no buffer revisited inside a timed run  -> n_bufs >= 2*n
        //   (b) working set exceeds the GPU last-level cache -> byte floor
        // (a) is the one that was missing: a 512 MB set still gave each buffer ~6 visits
        // per run on the large shape, and visits 2..6 were served from SLC.
        let n_bufs = (((ws_floor_mb * 1024 * 1024) / bytes_each).max(2)).max(2 * n);
        let mut ws: Vec<Vec<u8>> = Vec::with_capacity(n_bufs);
        ws.push(one);
        for k in 1..n_bufs {
            ws.push(rand_q8_0(
                d_in,
                d_out,
                0x51A9u32.wrapping_add(k as u32 * 0x9E37),
            ));
        }
        let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.002).cos()).collect();
        let weight_bytes = bytes_each;
        eprintln!(
            "  working set: {} buffers x {:.1} MB = {:.0} MB (floor {} MB)",
            n_bufs,
            bytes_each as f64 / 1e6,
            (n_bufs * bytes_each) as f64 / 1e6,
            ws_floor_mb
        );

        eprintln!(
            "\n=== q8 matvec  d_in={d_in} d_out={d_out} ({label})  weights={:.1} MB ===",
            weight_bytes as f64 / 1e6
        );
        eprintln!("  nsg nxpsg   med_us     min-max        cv%      GB/s   note");

        // What PRODUCTION picks, mirroring deferred.rs:2411. Getting this wrong is not
        // cosmetic: an earlier draft used the old clamp(d_in/128,1,8) form -- which now
        // survives only behind DS4_Q8_NSG_TUNED=0 as a revert switch -- and so reported
        // +38%/+93% "wins" that were really re-measuring a tuning banked in earlier work.
        let prod = (
            if d_out >= 8192 {
                1i16
            } else if d_out >= 1024 {
                2i16
            } else {
                4i16
            },
            if d_in % 256 == 0 {
                16i16
            } else if d_in % 128 == 0 {
                8i16
            } else {
                4i16
            },
        );

        let mut rows: Vec<(i16, i16, Stat)> = Vec::new();
        for &nsg in &nsgs {
            for &nxpsg in &nxpsgs {
                std::env::set_var("DS4_Q8_NSG", nsg.to_string());
                std::env::set_var("DS4_Q8_NXPSG", nxpsg.to_string());
                let run = || {
                    let scope = disp.batch_scope();
                    let xb = scope.upload_f32(&x);
                    // Upload every buffer in the working set, then walk them so a given
                    // buffer is revisited only after n_bufs-1 others have been streamed.
                    let wbs: Vec<_> = ws
                        .iter()
                        .map(|wi| scope.weight_q8_0_raw(wi, d_in * d_out))
                        .collect();
                    let mut outs = Vec::with_capacity(n);
                    for i in 0..n {
                        let wa = &wbs[(2 * i) % wbs.len()];
                        let wb2 = &wbs[(2 * i + 1) % wbs.len()];
                        let (a, b) = scope
                            .matvec_q8_0_pair_concurrent(
                                wa, &xb, d_in, d_out, wb2, &xb, d_in, d_out,
                            )
                            .expect("q8 matvec");
                        outs.push(a);
                        outs.push(b);
                    }
                    let refs: Vec<&_> = outs.iter().collect();
                    let _ = scope.flush_and_read_multi(&refs);
                };
                // 2 matvecs per pair call, so 2n dispatches.
                // weight_bytes is PER DISPATCH and the run issues 2*n of them; passing
                // `weight_bytes * 2` here as well double-counted and reported 2x the true
                // bandwidth, which read as a bogus above-peak / cache-resident signal.
                let st = timed(run, 2 * n, weight_bytes, 7);
                // Above physical peak means the weights came from cache, not DRAM: the
                // number is not a bandwidth and the ranking built on it is not meaningful.
                let over = peak.map(|p| st.gbps > p).unwrap_or(false);
                let tag = if over {
                    "!! CACHE-RESIDENT (over peak)"
                } else if (nsg, nxpsg) == prod {
                    "(production)"
                } else {
                    ""
                };
                eprintln!(
                    "  {:>3} {:>5}  {:>7.2}  {:>6.2}-{:<7.2} {:>5.1}  {:>8.0}   {}",
                    nsg, nxpsg, st.median_us, st.min_us, st.max_us, st.cv_pct, st.gbps, tag
                );
                rows.push((nsg, nxpsg, st));
            }
        }

        // Rank only if the winner clears the noise floor.
        let p = rows
            .iter()
            .find(|(a, b, _)| (*a, *b) == prod)
            .map(|(_, _, s)| s.median_us);
        let best = rows
            .iter()
            .min_by(|a, b| a.2.median_us.partial_cmp(&b.2.median_us).unwrap())
            .unwrap();
        if let Some(p) = p {
            let gain = (p / best.2.median_us - 1.0) * 100.0;
            let noise = rows.iter().map(|r| r.2.cv_pct).fold(0.0f64, f64::max);
            let verdict = if gain > noise * 2.0 {
                "SIGNIFICANT"
            } else {
                "WITHIN NOISE -- not a win"
            };
            eprintln!(
                "  -> best nsg={} nxpsg={}: {:.2} us vs production {:.2} us = {:+.1}%  [{}, worst cv {:.1}%]",
                best.0, best.1, best.2.median_us, p, gain, verdict, noise
            );
            if let Some(pk) = peak {
                let over = rows.iter().filter(|r| r.2.gbps > pk).count();
                if over > 0 {
                    eprintln!(
                        "  !! {} of {} configs exceed the {:.0} GB/s peak -- still measuring cache, \
                         not DRAM. Raise DS4_BENCH_WORKING_SET_MB; the ranking above is NOT \
                         a DRAM-bound result.",
                        over,
                        rows.len(),
                        pk
                    );
                }
            }
        }
    }
    std::env::remove_var("DS4_Q8_NSG");
    std::env::remove_var("DS4_Q8_NXPSG");
}
