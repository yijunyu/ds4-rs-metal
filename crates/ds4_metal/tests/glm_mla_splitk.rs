//! Split-K latent MLA decode vs the serial kernel. SYNTHETIC — no model needed.
//!
//! The GLM/DS4 models are 86-202 GB, so this drives `encode_glm_mla_attn_latent` directly with
//! synthetic buffers at the real GLM-5.2 shapes. That is the only way to get a number for this
//! path on a machine that cannot hold the model.
//!
//! The serial kernel dispatched nh threadgroups of ONE THREAD each -- nh threads for the whole
//! attention, each also occupying a 32-wide SIMD unit with a single active lane -- and walked
//! every KV position. Split-K uses (nh, nsplit) threadgroups of a full simdgroup.
//!
//! ⚠ NOT bit-identical: both the dot products and the KV walk are reassociated. The gate is
//! agreement to float noise; a wrong online-softmax merge is a MULTIPLICATIVE error and would
//! show up far above this tolerance.
//!
//! ⚠ MUST RUN SERIALLY: `-- --test-threads=1`. Both tests toggle the SAME `DS4_GLM_SPLITK`
//! env var, so in parallel they clobber each other and the serial arm silently runs split-K --
//! the ratio collapses to ~1.0x with a 0.00e0 diff, which is the tell.
//!
//!   cargo test -p ds4_metal --release --test glm_mla_splitk -- --ignored --nocapture --test-threads=1

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

/// GLM-5.2 MLA decode shapes.
const NH: usize = 96;
const KV_LORA: usize = 512;
const QK_ROPE: usize = 64;
const VHD: usize = 128;

fn q8_0_rows(rows: usize, kv_lora: usize) -> Vec<u8> {
    let nblk = kv_lora / 32;
    let mut w = vec![0u8; rows * nblk * 34];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 31 + 7) % 251) as u8;
    }
    for r in 0..rows {
        for b in 0..nblk {
            let o = (r * nblk + b) * 34;
            let d: u16 = [0x1c00u16, 0x2c00, 0x3400][(r + b) % 3]; // vary the scale
            w[o] = (d & 0xff) as u8;
            w[o + 1] = (d >> 8) as u8;
        }
    }
    w
}

#[test]
#[ignore]
fn splitk_matches_serial_and_is_faster() {
    let d = MetalDispatcher::new().expect("dispatcher");
    let vb = q8_0_rows(NH * VHD, KV_LORA);
    let n: usize = std::env::var("GLM_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);

    println!();
    println!(
        "{:>7} {:>11} {:>11} {:>9} {:>12}",
        "seq", "serial_ms", "splitk_ms", "speedup", "max_rel"
    );
    for seq in [1024usize, 2048, 4096, 8192] {
        let qk_low: Vec<f32> = (0..NH * KV_LORA)
            .map(|i| ((i % 71) as f32 * 0.01 - 0.35))
            .collect();
        let q_pe: Vec<f32> = (0..NH * QK_ROPE)
            .map(|i| ((i % 53) as f32 * 0.02 - 0.5))
            .collect();
        let latent: Vec<f32> = (0..seq * KV_LORA)
            .map(|i| ((i % 89) as f32 * 0.011 - 0.4))
            .collect();
        let k_pe: Vec<f32> = (0..seq * QK_ROPE)
            .map(|i| ((i % 47) as f32 * 0.013 - 0.3))
            .collect();

        let run = |splitk: bool| -> (f64, Vec<f32>) {
            std::env::set_var("DS4_GLM_SPLITK", if splitk { "1" } else { "0" });
            let mut t = Vec::new();
            let mut out = Vec::new();
            for _ in 0..=n {
                let sc = d.batch_scope();
                let a = d.resident_f32(&qk_low);
                let b = d.resident_f32(&q_pe);
                let c = d.resident_f32(&latent);
                let e = d.resident_f32(&k_pe);
                let o = sc
                    .encode_glm_mla_attn_latent(
                        &a, &b, &c, &e, &vb, seq, NH, KV_LORA, QK_ROPE, VHD, 0.08,
                    )
                    .expect("encode");
                let t0 = std::time::Instant::now();
                out = sc.flush_and_read(&o);
                t.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            t.remove(0);
            t.sort_by(|x, y| x.partial_cmp(y).unwrap());
            (t[0], out)
        };
        let (ms_s, o_s) = run(false);
        let (ms_k, o_k) = run(true);
        std::env::remove_var("DS4_GLM_SPLITK");

        let scale = o_s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = o_s
            .iter()
            .zip(&o_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rel = worst / scale.max(1e-9);
        println!(
            "{seq:>7} {ms_s:>11.2} {ms_k:>11.2} {:>8.2}x {rel:>12.2e}",
            ms_s / ms_k
        );
        assert!(
            o_k.iter().all(|v| v.is_finite()),
            "split-K produced non-finite at seq={seq}"
        );
        assert!(
            scale > 0.0,
            "degenerate reference output — test proves nothing"
        );
        assert!(
            rel < 2e-3,
            "split-K merge wrong at seq={seq}: rel {rel:.3e}"
        );
    }
}

/// Row MLA: split-K vs serial. Same synthetic-by-necessity approach.
///
/// ⚠ The serial kernel caches logits only for t < 2048 and RECOMPUTES the whole QK dot for
/// every position beyond that, so its cost jumps above seq=2048. The split-K version uses
/// online softmax and has no such cliff -- which is part of what is being measured here, so the
/// sweep deliberately spans that boundary.
#[test]
#[ignore]
fn row_splitk_matches_serial_and_is_faster() {
    let d = MetalDispatcher::new().expect("dispatcher");
    const QK_NOPE: usize = 128;
    let n: usize = std::env::var("GLM_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    println!();
    println!(
        "{:>7} {:>11} {:>11} {:>9} {:>12}",
        "seq", "serial_ms", "splitk_ms", "speedup", "max_rel"
    );
    for seq in [1024usize, 2048, 4096, 8192] {
        let k_stride = seq;
        let q_nope: Vec<f32> = (0..NH * QK_NOPE)
            .map(|i| ((i % 71) as f32 * 0.01 - 0.35))
            .collect();
        let q_pe: Vec<f32> = (0..NH * QK_ROPE)
            .map(|i| ((i % 53) as f32 * 0.02 - 0.5))
            .collect();
        let k_abs: Vec<f32> = (0..NH * k_stride * QK_NOPE)
            .map(|i| ((i % 89) as f32 * 0.007 - 0.3))
            .collect();
        let v_abs: Vec<f32> = (0..NH * k_stride * VHD)
            .map(|i| ((i % 67) as f32 * 0.009 - 0.28))
            .collect();
        let k_pe: Vec<f32> = (0..seq * QK_ROPE)
            .map(|i| ((i % 47) as f32 * 0.013 - 0.3))
            .collect();

        let run = |splitk: bool| -> (f64, Vec<f32>) {
            std::env::set_var("DS4_GLM_SPLITK", if splitk { "1" } else { "0" });
            let (mut t, mut out) = (Vec::new(), Vec::new());
            for _ in 0..=n {
                let sc = d.batch_scope();
                let a = d.resident_f32(&q_nope);
                let b = d.resident_f32(&q_pe);
                let c = d.resident_f32(&k_abs);
                let e = d.resident_f32(&v_abs);
                let f = d.resident_f32(&k_pe);
                let o = sc
                    .encode_glm_mla_attn_row(
                        &a, &b, &c, &e, &f, seq, NH, QK_NOPE, QK_ROPE, VHD, 0.08, k_stride,
                    )
                    .expect("encode");
                let t0 = std::time::Instant::now();
                out = sc.flush_and_read(&o);
                t.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            t.remove(0);
            t.sort_by(|x, y| x.partial_cmp(y).unwrap());
            (t[0], out)
        };
        let (ms_s, o_s) = run(false);
        let (ms_k, o_k) = run(true);
        std::env::remove_var("DS4_GLM_SPLITK");
        let scale = o_s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = o_s
            .iter()
            .zip(&o_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rel = worst / scale.max(1e-9);
        println!(
            "{seq:>7} {ms_s:>11.2} {ms_k:>11.2} {:>8.2}x {rel:>12.2e}",
            ms_s / ms_k
        );
        assert!(
            o_k.iter().all(|v| v.is_finite()),
            "row split-K non-finite at seq={seq}"
        );
        assert!(scale > 0.0, "degenerate reference");
        assert!(
            rel < 2e-3,
            "row split-K merge wrong at seq={seq}: rel {rel:.3e}"
        );
    }
}
