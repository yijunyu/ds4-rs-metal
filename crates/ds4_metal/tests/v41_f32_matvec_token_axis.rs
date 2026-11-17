//! Does the F32 matvec do N vectors from ONE dispatch, bit-for-bit equal to N
//! single-vector dispatches?
//!
//! Row 126 found the Coder export's type mix and named the arm the batched walk
//! still re-runs per slot: BF16, 67 tensors, `blk.N.ffn_gate_inp.weight` and its
//! siblings. `PlainWeight::BF16` has no kernel of its own -- it widens on the
//! host and dispatches the F32 matvec through `encode_matvec_args`, which
//! launches `MTLSize::new(groups, 1, 1)`. So gating the F32 arm gates BF16 too.
//!
//! **The token layout, read from the kernel and asserted here.**
//! `kernel_mul_mv_f32_f32_4` takes `r1 = tgpig.y`, selects its input vector as
//! `src1 + r1*nb11 + i12*nb12 + i13*nb13`, and writes
//! `dst + im*ne0*ne1 + r1*ne0` (dense.metal:1273, :1322). With `im = 0` and
//! `ne1 = N`, token `r1` reads at `r1*nb11` and writes at `r1*out_dim` -- both
//! contiguous token-major, and `nb11` is already `in_dim*4`. `nb12`/`nb13` are
//! the `z` dimension and stay at their row-0 values.
//!
//! Row 126 flagged a disagreement: the reference's `ds4_gpu_make_f32_mv_args`
//! scales `nb12`/`nb13` by `n_vec` while ours does not. That is a difference in
//! the `z` pitch, which this test does not exercise because `im` stays 0. The
//! test therefore settles the `y` axis and says nothing about `z`.
//!
//! Run: cargo test --release -p ds4_metal --test v41_f32_matvec_token_axis -- --nocapture

use ds4_metal::v41_bridge::V41Bridge;
use metal::{MTLResourceOptions, MTLSize};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One dispatch of the F32 matvec, for `n_tokens` vectors.
///
/// The argument table is `MatvecArgs::f32` with the two scalars row 126 named
/// changed: `ne11` and `ne1` become N, and the grid's `y` becomes N. Every
/// stride keeps its row-0 value, which is correct because `nb11` is already the
/// per-token pitch.
fn matvec(
    bridge: &V41Bridge,
    weight: &[f32],
    in_dim: u32,
    out_dim: u32,
    x: &[f32],
    n_tokens: u32,
) -> Vec<f32> {
    let device = bridge.device();
    let (name, nsg, nr0, smem) = ds4_metal::v41_bridge::plain_mv_dispatch_f32(in_dim);
    let pso = bridge.mv_pipeline_for_test(name, nsg).expect("f32 matvec pipeline");
    let shared = MTLResourceOptions::StorageModeShared;
    let mk = |v: &[f32]| {
        let b = device.new_buffer((v.len() * 4) as u64, shared);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.contents() as *mut u8, v.len() * 4);
        }
        b
    };
    let xbuf = mk(x);
    let wbuf = mk(weight);
    let out_len = out_dim as usize * n_tokens as usize;
    let obuf = device.new_buffer((out_len * 4) as u64, shared);

    let row_bytes = in_dim as u64 * 4;
    let args = ds4_metal::v41_bridge::MatvecArgs {
        ne00: in_dim as i32,
        ne01: out_dim as i32,
        ne02: 1,
        nb00: 4,
        nb01: row_bytes,
        nb02: row_bytes * out_dim as u64,
        nb03: row_bytes * out_dim as u64,
        ne10: in_dim as i32,
        ne11: n_tokens as i32,
        ne12: 1,
        nb10: 4,
        nb11: row_bytes,
        nb12: row_bytes,
        nb13: row_bytes,
        ne0: out_dim as i32,
        ne1: n_tokens as i32,
        nr0,
        r2: 1,
        r3: 1,
    };

    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(
        0,
        std::mem::size_of::<ds4_metal::v41_bridge::MatvecArgs>() as u64,
        &args as *const _ as *const _,
    );
    enc.set_buffer(1, Some(&wbuf), 0);
    enc.set_buffer(2, Some(&xbuf), 0);
    enc.set_buffer(3, Some(&obuf), 0);
    if smem > 0 {
        enc.set_threadgroup_memory_length(0, smem);
    }
    let groups = (out_dim as u64 + nr0 as u64 - 1) / nr0 as u64;
    // THE WIDENING: y = n_tokens instead of a hard 1.
    enc.dispatch_thread_groups(
        MTLSize::new(groups, n_tokens as u64, 1),
        MTLSize::new(32, nsg as u64, 1),
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(
        cb.status(),
        metal::MTLCommandBufferStatus::Completed,
        "the F32 matvec buffer did not complete"
    );
    let mut out = vec![0.0f32; out_len];
    unsafe {
        std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, out.as_mut_ptr(), out_len);
    }
    out
}

#[test]
fn the_f32_matvec_widens_to_n_vectors_bit_for_bit() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    // The router's real shape on the Coder export: 5120 in, 192 experts out.
    let in_dim = 5120u32;
    let out_dim = 192u32;
    let n_tokens = 4usize;

    // Distinct weights, small enough that no sum saturates.
    let mut weight = Vec::with_capacity(in_dim as usize * out_dim as usize);
    for r in 0..out_dim as usize {
        for c in 0..in_dim as usize {
            weight.push((((r * 31 + c * 7) % 251) as f32 * 1e-4) - 0.0125);
        }
    }
    // Distinct vectors per token, so a kernel that read vector 0 four times
    // would disagree with the wide arm.
    let mut x = Vec::with_capacity(n_tokens * in_dim as usize);
    for t in 0..n_tokens {
        for d in 0..in_dim as usize {
            x.push((((d * 13 + t * 7_919) % 1000) as f32 * 1.7e-3) - 0.4 + t as f32 * 0.09);
        }
    }

    let wide = matvec(&bridge, &weight, in_dim, out_dim, &x, n_tokens as u32);

    let mut narrow = Vec::with_capacity(wide.len());
    for t in 0..n_tokens {
        narrow.extend(matvec(
            &bridge,
            &weight,
            in_dim,
            out_dim,
            &x[t * in_dim as usize..(t + 1) * in_dim as usize],
            1,
        ));
    }
    assert_eq!(wide.len(), n_tokens * out_dim as usize);
    assert_eq!(wide.len(), narrow.len());

    let diff = bits(&wide).iter().zip(bits(&narrow).iter()).filter(|(a, b)| a != b).count();
    let finite = wide.iter().filter(|v| v.is_finite() && **v != 0.0).count();

    // The refuting class.
    let mut row0 = Vec::with_capacity(wide.len());
    for _ in 0..n_tokens {
        row0.extend(matvec(&bridge, &weight, in_dim, out_dim, &x[..in_dim as usize], 1));
    }
    let differ_row0 = bits(&wide).iter().zip(bits(&row0).iter()).filter(|(a, b)| a != b).count();

    eprintln!(
        "f32 matvec token axis: {n_tokens} x {in_dim} -> {} output floats; {diff} differ from \
         {n_tokens} single-vector dispatches; {finite} finite non-zero",
        wide.len()
    );
    eprintln!(
        "  control: {differ_row0} of {} differ from an answer that used vector 0 for all {n_tokens}",
        wide.len()
    );

    assert!(
        finite > wide.len() / 2,
        "only {finite} of {} outputs are finite non-zero, so the matvec did not run and any \
         agreement would be vacuous",
        wide.len()
    );
    assert_eq!(
        diff, 0,
        "{diff} of {} floats differ between one {n_tokens}-vector dispatch and {n_tokens} \
         single-vector dispatches; ne11/ne1 or the grid's y is wrong",
        wide.len()
    );
    assert!(
        differ_row0 > wide.len() / 2,
        "the wide arm differs from a vector-0-only answer in only {differ_row0} of {} floats, so \
         the token axis is barely exercised and the identity is near-vacuous",
        wide.len()
    );
}
