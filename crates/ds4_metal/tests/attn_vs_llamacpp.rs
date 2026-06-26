//! Our prefill attention vs ggml's FLASH_ATTN_EXT at matched shapes.
//!
//! Their per-kernel numbers (test-backend-ops, nb=1024 queries, 8 KV heads, GQA 4x, dh=128,
//! f16 K/V) are FLAT in context:
//!     kv=512 8.87 TF | 1024 9.21 | 2048 9.21 | 4096 9.27 | 8192 9.30
//! Perfectly linear in kv. Our fitted quadratic term is 2.35x theirs, so the scaling gap should
//! show up here as throughput that FALLS with kv while theirs holds.
//!
//! ⚠ FAIRNESS: their benchmark computes FULL attention (every query sees every key); ours is
//! CAUSAL, so at pos we process fewer key-blocks. Reporting our TFLOPS off the full-attention
//! formula would FLATTER US. This computes our effective FLOPs from the keys each query block
//! actually processes:  sum over blocks of (pos + block_last + 1) keys, x 4 x nh x dh.
//!
//!   cargo test -p ds4_metal --release --test attn_vs_llamacpp -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

#[test]
#[ignore]
fn attention_throughput_vs_context() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let nh = 32usize;
    let nkv = 8usize;
    let dh = 128usize;
    let group = nh / nkv;
    let kv_row = nkv * dh;
    let k = 1024usize; // query tokens per dispatch, matching their nb=1024
    let n: usize = std::env::var("ATT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let cap = 20000usize;

    // K/V rings, f32 (ours) -- theirs are f16, which is itself one of the differences.
    let ring_bytes = cap * kv_row * 4;
    let kbuf = d.kv_buffer_or_alloc(7200, ring_bytes);
    let vbuf = d.kv_buffer_or_alloc(7201, ring_bytes);
    {
        // Populate the rings once so every query attends real keys.
        let filler: Vec<f32> = (0..cap * kv_row)
            .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
            .collect();
        let sc = d.batch_scope();
        let fb = d.resident_f32(&filler);
        sc.encode_qwen_kv_store(&fb, &fb, &kbuf, &vbuf, kv_row, 0, cap)
            .expect("kv_store");
        sc.wait_all_and_drop();
    }

    println!();
    println!(
        "{:>7} {:>7} {:>10} {:>11} {:>11} {:>9}",
        "kv", "pos", "ms", "ours_TF", "theirs_TF", "gap"
    );
    // theirs, measured: kv -> TFLOPS
    let theirs: &[(usize, f64)] = &[
        (512, 8.87),
        (1024, 9.21),
        (2048, 9.21),
        (4096, 9.27),
        (8192, 9.30),
    ];

    for &(kv, their_tf) in theirs {
        if kv < k {
            continue; // need at least k keys for a k-query block
        }
        let pos = kv - k; // last query attends exactly kv keys
        let q: Vec<f32> = (0..k * nh * dh)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let qb = d.resident_f32(&q);
        // AMORTIZE THE FLUSH: a single dispatch per flush is dominated by the ~2.4 ms
        // command-buffer tax and would understate kernel throughput badly.
        const REP: usize = 8;
        let mut t = Vec::new();
        for _ in 0..=n {
            let sc = d.batch_scope();
            let mut last = None;
            for _ in 0..REP {
                last = Some(
                    sc.encode_qwen_attn_verify(
                        &qb,
                        &kbuf,
                        &vbuf,
                        k,
                        nh,
                        dh,
                        kv_row,
                        group,
                        pos,
                        1.0 / (dh as f32).sqrt(),
                    )
                    .expect("encode attn"),
                );
            }
            let t0 = std::time::Instant::now();
            let out = sc.flush_and_read(last.as_ref().unwrap());
            t.push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
            assert_eq!(out.len(), k * nh * dh, "unexpected output size");
        }
        t.remove(0); // drop warm-up
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ms = t[0];

        // CAUSAL FLOPs actually performed: QB=64 query blocks, each walking keys up to its own
        // last query. Counting the full k*kv rectangle would overstate our throughput.
        // QUERY-KEY PAIRS, not key-blocks: every query in a block walks the same key range,
        // so pairs = (queries in block) x (keys that block processes).
        const QB: usize = 64;
        let mut pairs = 0usize;
        let mut b = 0usize;
        while b < k {
            let last = (b + QB - 1).min(k - 1);
            let nq = last - b + 1;
            pairs += nq * (pos + last + 1);
            b += QB;
        }
        let flops = 4.0 * nh as f64 * dh as f64 * pairs as f64;
        let our_tf = flops / (ms / 1e3) / 1e12;
        println!(
            "{:>7} {:>7} {:>10.2} {:>11.2} {:>11.2} {:>8.2}x",
            kv,
            pos,
            ms,
            our_tf,
            their_tf,
            their_tf / our_tf
        );
    }
}

/// f16 K RING: bit-identity + A/B. K is staged to `half` either way, so storing the ring as f16
/// discards nothing the kernel was not already discarding — hence BIT-IDENTICAL is the gate, not
/// a tolerance. The win is halved K bytes plus one fewer convert per 4 elements, in a kernel
/// whose staging is ~57% of the instruction mix.
///
/// ⚠ The f16 ring here holds exactly the `half` rounding of the f32 ring, which is what
/// `kv_store` would write. Filling it any other way would make a bit-identity check meaningless.
#[test]
#[ignore]
fn kf16_ring_matches_and_timing() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let (group, kv_row) = (nh / nkv, nkv * dh);
    let k = 1024usize;
    let cap = 20000usize;
    let n: usize = std::env::var("ATT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);

    let filler: Vec<f32> = (0..cap * kv_row)
        .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
        .collect();
    let ring_bytes = cap * kv_row * 4;
    let kf32 = d.kv_buffer_or_alloc(7300, ring_bytes);
    let vf32 = d.kv_buffer_or_alloc(7301, ring_bytes);
    {
        let sc = d.batch_scope();
        let fb = d.resident_f32(&filler);
        sc.encode_qwen_kv_store(&fb, &fb, &kf32, &vf32, kv_row, 0, cap)
            .expect("kv_store");
        sc.wait_all_and_drop();
    }
    // f16 K ring: exactly the half rounding of the same values.
    let kf16 = d.kv_buffer_or_alloc(7302, cap * kv_row * 2);
    unsafe {
        let dst = kf16.contents() as *mut u16;
        for (i, &v) in filler.iter().enumerate() {
            *dst.add(i) = half_bits(v);
        }
    }

    println!();
    println!(
        "{:>7} {:>10} {:>10} {:>8} {:>10}",
        "kv", "f32_ms", "f16_ms", "ratio", "differing"
    );
    for kv in [1024usize, 2048, 4096, 8192] {
        let pos = kv - k;
        let q: Vec<f32> = (0..k * nh * dh)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let qb = d.resident_f32(&q);
        let scale = 1.0 / (dh as f32).sqrt();
        let run = |kf16_on: bool, ring: &metal::Buffer| -> (f64, Vec<f32>) {
            std::env::set_var("DS4_QWEN_ATTN_KF16", if kf16_on { "1" } else { "0" });
            const REP: usize = 8;
            let mut t = Vec::new();
            let mut out = Vec::new();
            for _ in 0..=n {
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_qwen_attn_verify(
                            &qb, ring, &vf32, k, nh, dh, kv_row, group, pos, scale,
                        )
                        .expect("attn"),
                    );
                }
                let t0 = std::time::Instant::now();
                out = sc.flush_and_read(last.as_ref().unwrap());
                t.push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
            }
            t.remove(0);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (t[0], out)
        };
        let (ms32, o32) = run(false, &kf32);
        let (ms16, o16) = run(true, &kf16);
        let ndiff = o32.iter().zip(&o16).filter(|(a, b)| a != b).count();
        println!(
            "{kv:>7} {ms32:>10.2} {ms16:>10.2} {:>7.3}x {ndiff:>10}",
            ms32 / ms16
        );
        assert!(
            o16.iter().all(|v| v.is_finite()),
            "f16-K path produced non-finite"
        );
        assert_eq!(
            ndiff, 0,
            "f16 K ring changed the result — K was supposed to be staged to half anyway"
        );
    }
    std::env::remove_var("DS4_QWEN_ATTN_KF16");
}

/// f32 -> IEEE half bit pattern, round-to-nearest-even, matching what the GPU convert produces.
fn half_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let mant = x & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let mant = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let round = (mant >> (shift - 1)) & 1;
        return sign | ((mant >> shift) + round) as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    let round = (mant >> 12) & 1;
    let sticky = (mant & 0xfff) != 0;
    let mut h = sign | ((exp as u16) << 10) | ((mant >> 13) as u16);
    if round == 1 && (sticky || (h & 1) == 1) {
        h += 1;
    }
    let _ = &mut exp;
    h
}

/// PV-PHASE PROFILE. ⚠ The probe arm computes WRONG VALUES on purpose — it is a timing
/// ablation, not a candidate kernel. It loads the V fragment from threadgroup memory instead of
/// the f32 ring, keeping the PV matmul identical so nothing is dead-code eliminated, and
/// offsetting the address so the compiler cannot CSE it with the `pf` load.
///
/// Interpretation stated BEFORE running:
///   large delta => the strided device V load dominates, and staging V into threadgroup memory
///                  (what ggml does) is worth the tgmem it would cost QB=64
///   small delta => the V load is NOT the 3.6x, and V-staging should not be built
#[test]
#[ignore]
fn pv_phase_profile() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let (group, kv_row) = (nh / nkv, nkv * dh);
    let k = 1024usize;
    let cap = 20000usize;
    let n: usize = std::env::var("ATT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);

    let filler: Vec<f32> = (0..cap * kv_row)
        .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
        .collect();
    let rb = cap * kv_row * 4;
    let kr = d.kv_buffer_or_alloc(7400, rb);
    let vr = d.kv_buffer_or_alloc(7401, rb);
    {
        let sc = d.batch_scope();
        let fb = d.resident_f32(&filler);
        sc.encode_qwen_kv_store(&fb, &fb, &kr, &vr, kv_row, 0, cap)
            .expect("kv_store");
        sc.wait_all_and_drop();
    }
    println!();
    println!(
        "{:>7} {:>11} {:>11} {:>9} {:>14}",
        "kv", "ring_ms", "probe_ms", "ratio", "V-load share"
    );
    for kv in [1024usize, 2048, 4096, 8192] {
        let pos = kv - k;
        let q: Vec<f32> = (0..k * nh * dh)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let qb = d.resident_f32(&q);
        let scale = 1.0 / (dh as f32).sqrt();
        let run = |probe: bool| -> f64 {
            std::env::set_var("DS4_QWEN_ATTN_VPROBE", if probe { "1" } else { "0" });
            const REP: usize = 8;
            let mut t = Vec::new();
            for _ in 0..=n {
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_qwen_attn_verify(
                            &qb, &kr, &vr, k, nh, dh, kv_row, group, pos, scale,
                        )
                        .expect("attn"),
                    );
                }
                let t0 = std::time::Instant::now();
                let out = sc.flush_and_read(last.as_ref().unwrap());
                t.push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
                assert!(
                    out.iter().any(|v| *v != 0.0),
                    "degenerate output — probe was eliminated"
                );
            }
            t.remove(0);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            t[0]
        };
        let ring = run(false);
        let probe = run(true);
        println!(
            "{kv:>7} {ring:>11.2} {probe:>11.2} {:>8.3}x {:>13.0}%",
            ring / probe,
            100.0 * (ring - probe) / ring
        );
    }
    std::env::remove_var("DS4_QWEN_ATTN_VPROBE");
}

/// FULL PHASE BUDGET for the attention kernel. Each arm removes ONE phase's cost while leaving
/// the data flow intact, so the delta is that phase's share. ⚠ All probe arms compute WRONG
/// VALUES — these are upper bounds on what optimising a phase could ever be worth, not speedups.
#[test]
#[ignore]
fn attention_phase_budget() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let (group, kv_row) = (nh / nkv, nkv * dh);
    let k = 1024usize;
    let cap = 20000usize;
    let n: usize = std::env::var("ATT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);

    let filler: Vec<f32> = (0..cap * kv_row)
        .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
        .collect();
    let rb = cap * kv_row * 4;
    let kr = d.kv_buffer_or_alloc(7500, rb);
    let vr = d.kv_buffer_or_alloc(7501, rb);
    {
        let sc = d.batch_scope();
        let fb = d.resident_f32(&filler);
        sc.encode_qwen_kv_store(&fb, &fb, &kr, &vr, kv_row, 0, cap)
            .expect("kv_store");
        sc.wait_all_and_drop();
    }
    let clear = || {
        std::env::remove_var("DS4_QWEN_ATTN_PROBE");
        std::env::remove_var("DS4_QWEN_ATTN_VPROBE");
    };
    println!();
    println!("phase shares of attention (upper bounds; probes compute wrong values)");
    println!(
        "{:>7} {:>10} {:>9} {:>9} {:>9} {:>9}",
        "kv", "base_ms", "Vload", "K^T-transp", "exp", "diag-resc"
    );
    for kv in [1024usize, 2048, 4096, 8192] {
        let pos = kv - k;
        let q: Vec<f32> = (0..k * nh * dh)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let qb = d.resident_f32(&q);
        let scale = 1.0 / (dh as f32).sqrt();
        let time = || -> (f64, bool) {
            const REP: usize = 8;
            let mut t = Vec::new();
            let mut degenerate = false;
            for _ in 0..=n {
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_qwen_attn_verify(
                            &qb, &kr, &vr, k, nh, dh, kv_row, group, pos, scale,
                        )
                        .expect("attn"),
                    );
                }
                let t0 = std::time::Instant::now();
                let out = sc.flush_and_read(last.as_ref().unwrap());
                t.push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
                // A degenerate arm means the compiler ate the phase -- its timing is
                // meaningless. Flag it rather than aborting, so the other arms still report.
                degenerate = !out.iter().any(|v| *v != 0.0 && v.is_finite());
            }
            t.remove(0);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (t[0], degenerate)
        };
        clear();
        let (base, _) = time();
        std::env::set_var("DS4_QWEN_ATTN_VPROBE", "1");
        let (vload, vdeg) = time();
        clear();
        let mut cells = vec![fmt_share(base, vload, vdeg)];
        for probe in ["ktrans", "pexp", "rescale"] {
            std::env::set_var("DS4_QWEN_ATTN_PROBE", probe);
            let (ms, deg) = time();
            cells.push(fmt_share(base, ms, deg));
            clear();
        }
        println!(
            "{kv:>7} {base:>10.2} {:>9} {:>9} {:>9} {:>9}",
            cells[0], cells[1], cells[2], cells[3]
        );
    }
    clear();
}

/// Phase share, or "DEGEN" if the probe arm produced no usable output (compiler ate the phase,
/// so its timing means nothing).
fn fmt_share(base: f64, probe: f64, degenerate: bool) -> String {
    if degenerate {
        "DEGEN".to_string()
    } else {
        format!("{:.0}%", 100.0 * (base - probe) / base)
    }
}

/// O-rescale skip when corr == 1: bit-identity + A/B. The rescale is the largest attention
/// phase (24-27% by ablation) and is an identity whenever a key block did not raise the running
/// max. Expect BIT-IDENTICAL: diag(1)*O = O exactly for finite values.
#[test]
#[ignore]
fn rescale_skip_matches_and_timing() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let (group, kv_row) = (nh / nkv, nkv * dh);
    let k = 1024usize;
    let cap = 20000usize;
    let n: usize = std::env::var("ATT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let filler: Vec<f32> = (0..cap * kv_row)
        .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
        .collect();
    let rb = cap * kv_row * 4;
    let kr = d.kv_buffer_or_alloc(7600, rb);
    let vr = d.kv_buffer_or_alloc(7601, rb);
    {
        let sc = d.batch_scope();
        let fb = d.resident_f32(&filler);
        sc.encode_qwen_kv_store(&fb, &fb, &kr, &vr, kv_row, 0, cap)
            .expect("kv_store");
        sc.wait_all_and_drop();
    }
    println!();
    println!(
        "{:>7} {:>10} {:>10} {:>9} {:>11}",
        "kv", "base_ms", "skip_ms", "ratio", "differing"
    );
    for kv in [1024usize, 2048, 4096, 8192] {
        let pos = kv - k;
        let q: Vec<f32> = (0..k * nh * dh)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let qb = d.resident_f32(&q);
        let scale = 1.0 / (dh as f32).sqrt();
        let run = |skip: bool| -> (f64, Vec<f32>) {
            std::env::set_var("DS4_QWEN_ATTN_RSKIP", if skip { "1" } else { "0" });
            const REP: usize = 8;
            let (mut t, mut out) = (Vec::new(), Vec::new());
            for _ in 0..=n {
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_qwen_attn_verify(
                            &qb, &kr, &vr, k, nh, dh, kv_row, group, pos, scale,
                        )
                        .expect("attn"),
                    );
                }
                let t0 = std::time::Instant::now();
                out = sc.flush_and_read(last.as_ref().unwrap());
                t.push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
            }
            t.remove(0);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (t[0], out)
        };
        let (b, ob) = run(false);
        let (sk, os) = run(true);
        let ndiff = ob.iter().zip(&os).filter(|(x, y)| x != y).count();
        let worst = ob
            .iter()
            .zip(&os)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!("{kv:>7} {b:>10.2} {sk:>10.2} {:>8.3}x {ndiff:>11}", b / sk);
        assert!(
            os.iter().all(|v| v.is_finite()),
            "rskip produced non-finite"
        );
        assert!(os.iter().any(|v| *v != 0.0), "rskip produced all zeros");
        assert_eq!(
            ndiff, 0,
            "rescale skip changed the result (max|Δ|={worst:.3e}) — \
                   diag(1)*O should be an exact identity"
        );
    }
    std::env::remove_var("DS4_QWEN_ATTN_RSKIP");
}

/// FULL phase budget against the CURRENT default (rescale-skip on). Re-measured because the
/// baseline changed: the 24-27% rescale is already gone, so old shares no longer apply.
///
/// qkt/pv cut the head-dim loop to 1 fragment of 16, so the raw delta is 15/16 of that phase and
/// is scaled by 16/15. kstage keeps the threadgroup write and drops only the device read+convert.
#[test]
#[ignore]
fn attention_phase_budget_v2() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let (nh, nkv, dh) = (32usize, 8usize, 128usize);
    let (group, kv_row) = (nh / nkv, nkv * dh);
    let k = 1024usize;
    let cap = 20000usize;
    let n: usize = std::env::var("ATT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let filler: Vec<f32> = (0..cap * kv_row)
        .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
        .collect();
    let rb = cap * kv_row * 4;
    let kr = d.kv_buffer_or_alloc(7700, rb);
    let vr = d.kv_buffer_or_alloc(7701, rb);
    {
        let sc = d.batch_scope();
        let fb = d.resident_f32(&filler);
        sc.encode_qwen_kv_store(&fb, &fb, &kr, &vr, kv_row, 0, cap)
            .expect("kv_store");
        sc.wait_all_and_drop();
    }
    println!();
    println!(
        "phase shares vs CURRENT default (rescale-skip ON); upper bounds, probes are wrong-valued"
    );
    println!(
        "{:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "kv", "base_ms", "QK^T", "PV-mm", "Kstage", "Vload", "rescale"
    );
    for kv in [1024usize, 2048, 4096, 8192] {
        let pos = kv - k;
        let q: Vec<f32> = (0..k * nh * dh)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let qb = d.resident_f32(&q);
        let scale = 1.0 / (dh as f32).sqrt();
        let time = || -> (f64, bool) {
            const REP: usize = 8;
            let (mut t, mut deg) = (Vec::new(), false);
            for _ in 0..=n {
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_qwen_attn_verify(
                            &qb, &kr, &vr, k, nh, dh, kv_row, group, pos, scale,
                        )
                        .expect("attn"),
                    );
                }
                let t0 = std::time::Instant::now();
                let out = sc.flush_and_read(last.as_ref().unwrap());
                t.push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
                deg = !out.iter().any(|v| *v != 0.0 && v.is_finite());
            }
            t.remove(0);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (t[0], deg)
        };
        std::env::remove_var("DS4_QWEN_ATTN_PROBE");
        std::env::remove_var("DS4_QWEN_ATTN_VPROBE");
        let (base, _) = time();
        let mut cells = Vec::new();
        for (probe, scale_up) in [
            ("qkt", 16.0 / 15.0),
            ("pv", 16.0 / 15.0),
            ("kstage", 1.0),
            ("sm", 1.0),
            ("pvhalf", 1.0),
            ("pvunroll", 1.0),
        ] {
            std::env::set_var("DS4_QWEN_ATTN_PROBE", probe);
            let (ms, deg) = time();
            std::env::remove_var("DS4_QWEN_ATTN_PROBE");
            cells.push(if deg {
                "DEGEN".into()
            } else {
                format!("{:.0}%", scale_up * 100.0 * (base - ms) / base)
            });
        }
        std::env::set_var("DS4_QWEN_ATTN_VPROBE", "1");
        let (vms, vdeg) = time();
        std::env::remove_var("DS4_QWEN_ATTN_VPROBE");
        cells.push(fmt_share(base, vms, vdeg));
        std::env::set_var("DS4_QWEN_ATTN_PROBE", "rescale");
        let (rms, rdeg) = time();
        std::env::remove_var("DS4_QWEN_ATTN_PROBE");
        cells.push(fmt_share(base, rms, rdeg));
        println!(
            "{kv:>7} {base:>9.2} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
            cells[0], cells[1], cells[2], cells[3], cells[4], cells[5], cells[6], cells[7]
        );
    }
}
