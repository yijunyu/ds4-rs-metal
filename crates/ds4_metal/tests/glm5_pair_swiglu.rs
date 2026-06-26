//! Phase-A milestone: does antirez's FUSED pair_swiglu kernel (gate+up+silu+route
//! in one SIMD-group-reduced, shmem-grid, register-blocked dispatch) beat our naive
//! per-expert path (2 separate glm_matvec_iq2_xxs + host silu per expert) — in both
//! correctness (~fp tolerance; the fused kernel reduces in a different order) and
//! GPU time — for GLM's IQ2_XXS experts at the real shape (8 experts, d_in=6144,
//! d_ffn=2048)? A no-model microbench that isolates the kernel-efficiency 7× claim.
//!
//! Requires the antirez bridge: build with DS4_UPSTREAM_DIR=$HOME/work/ds4.

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;
use std::time::Instant;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
fn pair_swiglu_iq2_xxs_vs_naive() {
    let d = MetalDispatcher::new().expect("metal");
    let (n_active, d_in, d_ffn) = (8usize, 6144usize, 2048usize);
    let blk = 66usize;
    let n_blk = d_in / 256;
    let estride = d_ffn * n_blk * blk; // one expert's [d_ffn, d_in] iq2 bytes
    let mut s = 0x9E37_79B1_1234u64;

    // valid random iq2_xxs experts (f16 scale small positive → no NaN)
    let mut gate = vec![0u8; n_active * estride];
    let mut up = vec![0u8; n_active * estride];
    for buf in [&mut gate, &mut up] {
        for b in buf.chunks_mut(blk) {
            let hv = ((0x0Cu16 + (lcg(&mut s) as u16 & 3)) << 10) | (lcg(&mut s) as u16 & 0x3ff);
            b[0] = hv as u8;
            b[1] = (hv >> 8) as u8;
            for x in &mut b[2..] {
                *x = lcg(&mut s) as u8;
            }
        }
    }
    let x: Vec<f32> = (0..d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let ids: Vec<i32> = (0..n_active as i32).collect();
    let weights: Vec<f32> = (0..n_active)
        .map(|_| (lcg(&mut s) % 1000) as f32 / 1000.0)
        .collect();

    // ── fused (one dispatch, NO-COPY weights — like the real slot-cache path) ──
    let fused = d
        .glm_pair_swiglu_iq2_xxs(&gate, &up, &x, &ids, &weights, n_active, d_in, d_ffn)
        .expect("fused");

    // ── naive reference (per-expert: 2 matvecs + host silu·mul·weight) ──
    let mut refv = vec![0.0f32; n_active * d_ffn];
    for e in 0..n_active {
        let ge = &gate[e * estride..(e + 1) * estride];
        let ue = &up[e * estride..(e + 1) * estride];
        let gv = d.glm_matvec_iq2_xxs(ge, &x, d_ffn).expect("gate");
        let uv = d.glm_matvec_iq2_xxs(ue, &x, d_ffn).expect("up");
        for j in 0..d_ffn {
            refv[e * d_ffn + j] = silu(gv[j]) * uv[j] * weights[e];
        }
    }

    // correctness: relaxed (SIMD reduce + kernel silu vs libm) — expect ~1e-3 rel
    let (mut maxabs, mut maxrel) = (0.0f32, 0.0f32);
    for (a, b) in fused.iter().zip(&refv) {
        let da = (a - b).abs();
        maxabs = maxabs.max(da);
        let denom = b.abs().max(1e-3);
        maxrel = maxrel.max(da / denom);
    }
    eprintln!("[pair_swiglu] correctness: max|Δ|={maxabs:.3e} maxrel={maxrel:.3e}");

    // timing: best-of-N each (single-dispatch GPU op)
    let reps = 30;
    let t_fused = {
        let t = Instant::now();
        for _ in 0..reps {
            let _ = d
                .glm_pair_swiglu_iq2_xxs(&gate, &up, &x, &ids, &weights, n_active, d_in, d_ffn)
                .unwrap();
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    let t_naive = {
        let t = Instant::now();
        for _ in 0..reps {
            for e in 0..n_active {
                let ge = &gate[e * estride..(e + 1) * estride];
                let ue = &up[e * estride..(e + 1) * estride];
                let gv = d.glm_matvec_iq2_xxs(ge, &x, d_ffn).unwrap();
                let uv = d.glm_matvec_iq2_xxs(ue, &x, d_ffn).unwrap();
                let mut _acc = 0.0f32;
                for j in 0..d_ffn {
                    _acc += silu(gv[j]) * uv[j] * weights[e];
                }
            }
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    eprintln!(
        "[pair_swiglu] TIME/layer: fused {:.3}ms  naive {:.3}ms  speedup {:.2}x",
        t_fused * 1e3,
        t_naive * 1e3,
        t_naive / t_fused
    );
    assert!(
        maxrel < 5e-2,
        "pair_swiglu correctness off: maxrel {maxrel:.3e}"
    );
}

#[test]
fn pair_swiglu_iq1_s_vs_naive() {
    let d = MetalDispatcher::new().expect("metal");
    let (n_active, d_in, d_ffn) = (8usize, 6144usize, 2048usize);
    let blk = 50usize; // iq1_s block bytes / 256 weights
    let n_blk = d_in / 256;
    let estride = d_ffn * n_blk * blk;
    let mut s = 0x1D1_5EED_0000u64 ^ 0xABCD;

    // valid random iq1_s experts (f16 scale small positive; qs/qh random → gi<2048)
    let mut gate = vec![0u8; n_active * estride];
    let mut up = vec![0u8; n_active * estride];
    for buf in [&mut gate, &mut up] {
        for b in buf.chunks_mut(blk) {
            let hv = ((0x0Cu16 + (lcg(&mut s) as u16 & 3)) << 10) | (lcg(&mut s) as u16 & 0x3ff);
            b[0] = hv as u8;
            b[1] = (hv >> 8) as u8;
            for x in &mut b[2..] {
                *x = lcg(&mut s) as u8;
            }
        }
    }
    let x: Vec<f32> = (0..d_in)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let ids: Vec<i32> = (0..n_active as i32).collect();
    let weights: Vec<f32> = (0..n_active)
        .map(|_| (lcg(&mut s) % 1000) as f32 / 1000.0)
        .collect();

    let fused = d
        .glm_pair_swiglu_iq1_s(&gate, &up, &x, &ids, &weights, n_active, d_in, d_ffn)
        .expect("fused iq1_s");
    let mut refv = vec![0.0f32; n_active * d_ffn];
    for e in 0..n_active {
        let gv = d
            .glm_matvec_iq1_s(&gate[e * estride..(e + 1) * estride], &x, d_ffn)
            .expect("g");
        let uv = d
            .glm_matvec_iq1_s(&up[e * estride..(e + 1) * estride], &x, d_ffn)
            .expect("u");
        for j in 0..d_ffn {
            refv[e * d_ffn + j] = silu(gv[j]) * uv[j] * weights[e];
        }
    }
    let (mut maxabs, mut maxrel) = (0.0f32, 0.0f32);
    for (a, b) in fused.iter().zip(&refv) {
        let da = (a - b).abs();
        maxabs = maxabs.max(da);
        maxrel = maxrel.max(da / b.abs().max(1e-3));
    }
    let reps = 30;
    let t_fused = {
        let t = Instant::now();
        for _ in 0..reps {
            let _ = d
                .glm_pair_swiglu_iq1_s(&gate, &up, &x, &ids, &weights, n_active, d_in, d_ffn)
                .unwrap();
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    let t_naive = {
        let t = Instant::now();
        for _ in 0..reps {
            for e in 0..n_active {
                let gv = d
                    .glm_matvec_iq1_s(&gate[e * estride..(e + 1) * estride], &x, d_ffn)
                    .unwrap();
                let uv = d
                    .glm_matvec_iq1_s(&up[e * estride..(e + 1) * estride], &x, d_ffn)
                    .unwrap();
                let mut _acc = 0.0f32;
                for j in 0..d_ffn {
                    _acc += silu(gv[j]) * uv[j] * weights[e];
                }
            }
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    eprintln!("[pair_swiglu-iq1s] correctness: max|Δ|={maxabs:.3e} maxrel={maxrel:.3e}");
    eprintln!(
        "[pair_swiglu-iq1s] TIME/layer: fused {:.3}ms naive {:.3}ms speedup {:.2}x",
        t_fused * 1e3,
        t_naive * 1e3,
        t_naive / t_fused
    );
    assert!(
        maxrel < 5e-2,
        "iq1_s pair_swiglu correctness off: maxrel {maxrel:.3e}"
    );
}

#[test]
fn down_sum_iq3_xxs_vs_naive() {
    let d = MetalDispatcher::new().expect("metal");
    // down: [hidden, d_ffn] per expert; input mid [n_active, d_ffn]; output [hidden].
    let (n_active, d_ffn, hidden) = (8usize, 2048usize, 6144usize);
    let blk = 98usize; // iq3_xxs block bytes
    let n_blk = d_ffn / 256;
    let estride = hidden * n_blk * blk;
    let mut s = 0x3D3_5EED_0000u64 ^ 0xF00D;
    let mut down = vec![0u8; n_active * estride];
    for b in down.chunks_mut(blk) {
        let hv = ((0x0Cu16 + (lcg(&mut s) as u16 & 3)) << 10) | (lcg(&mut s) as u16 & 0x3ff);
        b[0] = hv as u8;
        b[1] = (hv >> 8) as u8;
        for x in &mut b[2..] {
            *x = lcg(&mut s) as u8;
        }
    }
    // per-expert activations mid [n_active * d_ffn]
    let mid: Vec<f32> = (0..n_active * d_ffn)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let ids: Vec<i32> = (0..n_active as i32).collect();

    let fused = d
        .glm_down_sum_iq3_xxs(&down, &mid, &ids, n_active, d_ffn, hidden)
        .expect("fused down");
    // naive: per-expert down matvec + host sum over experts
    let mut refv = vec![0.0f32; hidden];
    for e in 0..n_active {
        let de = &down[e * estride..(e + 1) * estride];
        let me = &mid[e * d_ffn..(e + 1) * d_ffn];
        let dv = d.glm_matvec_iq3_xxs(de, me, hidden).expect("down_e");
        for j in 0..hidden {
            refv[j] += dv[j];
        }
    }
    let (mut maxabs, mut maxrel) = (0.0f32, 0.0f32);
    for (a, b) in fused.iter().zip(&refv) {
        let da = (a - b).abs();
        maxabs = maxabs.max(da);
        maxrel = maxrel.max(da / b.abs().max(1e-3));
    }
    let reps = 30;
    let t_fused = {
        let t = Instant::now();
        for _ in 0..reps {
            let _ = d
                .glm_down_sum_iq3_xxs(&down, &mid, &ids, n_active, d_ffn, hidden)
                .unwrap();
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    let t_naive = {
        let t = Instant::now();
        for _ in 0..reps {
            let mut acc = vec![0.0f32; hidden];
            for e in 0..n_active {
                let de = &down[e * estride..(e + 1) * estride];
                let me = &mid[e * d_ffn..(e + 1) * d_ffn];
                let dv = d.glm_matvec_iq3_xxs(de, me, hidden).unwrap();
                for j in 0..hidden {
                    acc[j] += dv[j];
                }
            }
            std::hint::black_box(&acc);
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    eprintln!("[down-sum-iq3xxs] correctness: max|Δ|={maxabs:.3e} maxrel={maxrel:.3e}");
    eprintln!(
        "[down-sum-iq3xxs] TIME/layer: fused {:.3}ms naive {:.3}ms speedup {:.2}x",
        t_fused * 1e3,
        t_naive * 1e3,
        t_naive / t_fused
    );
    assert!(
        maxrel < 5e-2,
        "down_sum correctness off: maxrel {maxrel:.3e}"
    );
}
