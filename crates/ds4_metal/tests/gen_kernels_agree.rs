//! Every wired codegen-emitted kernel must agree with the hand-written kernel it replaces.
//!
//! This is deliberately NOT the standalone-harness shape that let three defects through in
//! this workstream (see `ROPE_KERNEL_WAS_STALE.md`): those harnesses supplied their own
//! inputs AND their own reference, so they validated a kernel against itself -- one shipped
//! for weeks computing `x_lo*cos - x_lo*sin` while reporting 0 mismatches.
//!
//! Here the reference is the SHIPPED kernel, reached through the same engine entry point
//! with the same buffers, flipping only the `DS4_GEN_*` switch. A wrong operand, a
//! transposed layout, or a dropped cell index shows up as a divergence.
//!
//! Covers the two kernels THIS commit wires. `vec_add`, `matvec` and `rope` route to
//! upstream's own generated kernels (`ensure_glm_*_generated_pipeline`), which predate
//! this branch -- upstream's rope in particular bakes theta/dh as function constants and
//! derives freq[i] per lane, avoiding the CPU transcendentals and table uploads the
//! version on this branch paid. Their agreement is upstream's to assert, not this file's.

use ds4_metal::MetalDispatcher;

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as i32 % 200) as f32 / 100.0
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// f16 weight bytes in the no-copy mmap layout the engine reads. `f16_cast` is private to
/// the crate, and the values here are chosen to be exactly representable, so a
/// round-to-nearest conversion is enough.
fn f16_bytes(w: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; w.len() * 2];
    for (i, &v) in w.iter().enumerate() {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (b & 0x007f_ffff) >> 13;
        let h = if v == 0.0 {
            sign
        } else if exp <= 0 {
            sign
        } else if exp >= 0x1f {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | mant as u16
        };
        let _ = &mut exp;
        out[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
    }
    out
}

#[test]
fn gen_silu_mul_matches_handwritten() {
    let disp = match MetalDispatcher::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip: {e}");
            return;
        }
    };
    let n = 9728usize;
    let mut s = 0x2222u32;
    let g: Vec<f32> = (0..n).map(|_| lcg(&mut s)).collect();
    let u: Vec<f32> = (0..n).map(|_| lcg(&mut s)).collect();

    let mut run = |gen: bool| -> Vec<f32> {
        if gen {
            std::env::set_var("DS4_GEN_SILU", "1")
        } else {
            std::env::remove_var("DS4_GEN_SILU")
        }
        let scope = disp.batch_scope();
        let gb = scope.upload_f32(&g);
        let ub = scope.upload_f32(&u);
        let out = scope.encode_glm_silu_mul(&gb, &ub).expect("silu_mul");
        scope.flush_and_read(&out)
    };
    let want = run(false);
    let got = run(true);
    let d = max_abs(&want, &got);
    assert!(
        d <= 1e-6,
        "generated silu_mul diverges from hand-written: max_abs={d:e}"
    );
    eprintln!("gen_silu_mul: max_abs={d:e}");
}

#[test]
fn gen_gemm_t_matches_handwritten() {
    let disp = match MetalDispatcher::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip: {e}");
            return;
        }
    };
    let (d_in, d_out, k) = (128usize, 64usize, 8usize);
    let mut rng = 0x5555u32;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };
    // W is [d_out][d_in] -- the engine's layout, which the transposed load reads directly.
    // The untransposed twin gets 812/1024 lanes wrong on exactly this arrangement.
    let w: Vec<f32> = (0..d_in * d_out)
        .map(|_| ((next() % 256) as i32 - 128) as f32 / 256.0)
        .collect();
    let x: Vec<f32> = (0..k * d_in)
        .map(|i| (i as f32 * 0.011).cos() * 0.9)
        .collect();
    let wb_bytes = f16_bytes(&w);

    let mut run = |gen: bool| -> Vec<f32> {
        if gen {
            std::env::set_var("DS4_GEN_GEMM", "1")
        } else {
            std::env::remove_var("DS4_GEN_GEMM")
        }
        let scope = disp.batch_scope();
        let wb = scope.weight_f16(&wb_bytes);
        let xb = scope.upload_f32(&x);
        let out = scope
            .matmul_f16_k(&wb, &xb, d_in, d_out, k)
            .expect("matmul_f16_k");
        scope.flush_and_read(&out)
    };
    let want = run(false);
    let got = run(true);
    // simdgroup_half8x8 accumulates in HALF, so this tolerance is necessarily looser than
    // the f32 paths -- 2.3e-03 relative was the standalone figure at these shapes.
    let d = max_abs(&want, &got);
    assert!(
        d <= 5e-2,
        "generated gemm_t diverges from hand-written: max_abs={d:e}"
    );
    eprintln!("gen_gemm_t: max_abs={d:e}");
}
