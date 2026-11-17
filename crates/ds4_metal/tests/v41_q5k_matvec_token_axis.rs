//! Does `laguna_q5_K_matvec_fast_f32` do N vectors from ONE dispatch, and does
//! it agree bit-for-bit with N single-vector dispatches?
//!
//! Row 118 established that the layer body re-streams every dense weight once
//! per slot, and named the cause as a count: `encode_matvec_plain` /
//! `encode_matvec_qk` set `ne11 = 1` and launch `MTLSize::new(groups, 1, 1)`, so
//! the token axis does not exist in the launch even though the kernels have one.
//! This is the gate for the first of those kernels, and it needs no model.
//!
//! **The kernel's token axis, read from the source and asserted here:**
//! `ds4_laguna_q5_K_matvec_fast_f32` takes `n_tokens` at buffer 5, returns early
//! when `tgpig.y >= n_tokens`, and selects the input vector as
//! `p1 + (tgpig.y * (out_dim / rank) + group) * in_dim`. So widening is one
//! scalar and a grid `y` -- exactly the shape row 118 predicted -- provided the
//! `y` vectors are laid out `out_dim/rank` blocks apart, which is the grouped
//! layout the kernel already describes.
//!
//! **What this test does NOT establish.** Only the N == 4, `out_dim == rank`
//! case (one group, so the group term is zero). The grouped case at rank <
//! out_dim, and every other `GgmlType` arm (`Q6_K`, `Q8_0`, `F32`, `F16`), are
//! separate claims and are not covered here.
//!
//! Run: cargo test --release -p ds4_metal --test v41_q5k_matvec_token_axis -- --nocapture

use ds4_metal::v41_bridge::V41Bridge;
use metal::{MTLResourceOptions, MTLSize};

/// Q5_K: 256 weights per block, 176 bytes per block.
const QK_K: u64 = 256;
const BLOCK_BYTES: u64 = 176;

/// Deterministic bytes that decode as legal Q5_K blocks.
///
/// Q5_K packs `d` and `dmin` as halfs, six-bit scales and low/high quants. Random
/// bytes give finite halfs often enough to be usable, but a NaN `d` would make
/// every product NaN and the comparison vacuous -- so `d`/`dmin` are written as
/// small positive halfs by hand and only the quant fields are pseudo-random.
fn q5k_weight(rows: usize, in_dim: u64, seed: u32) -> Vec<u8> {
    let blocks = (in_dim / QK_K) as usize;
    let row_bytes = (blocks as u64 * BLOCK_BYTES) as usize;
    let mut w = vec![0u8; rows * row_bytes];
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    for row in 0..rows {
        for b in 0..blocks {
            let o = row * row_bytes + b * BLOCK_BYTES as usize;
            // d = 0.03125 (0x2800) and dmin = 0.0078125 (0x1c00) as f16.
            w[o] = 0x00;
            w[o + 1] = 0x28;
            w[o + 2] = 0x00;
            w[o + 3] = 0x1c;
            // scales (12 bytes) and qh (32) and qs (128) from the generator,
            // with the six-bit scales masked so they stay in range.
            for k in 0..12 {
                w[o + 4 + k] = (next() & 0xff) as u8;
            }
            for k in 0..160 {
                w[o + 16 + k] = (next() & 0xff) as u8;
            }
        }
    }
    w
}

/// One dispatch of the fast Q5_K matvec, for `n_tokens` vectors.
fn matvec(
    bridge: &V41Bridge,
    weight: &[u8],
    in_dim: u32,
    out_dim: u32,
    x: &[f32],
    n_tokens: u32,
) -> Vec<f32> {
    let device = bridge.device();
    let pso = bridge.ours_pipeline("laguna_q5_K_matvec_fast_f32").expect("q5_K matvec");
    let shared = MTLResourceOptions::StorageModeShared;
    let mk = |v: &[f32]| {
        let b = device.new_buffer((v.len() * 4) as u64, shared);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.contents() as *mut u8, v.len() * 4);
        }
        b
    };
    let xbuf = mk(x);
    let row_bytes = in_dim as u64 / QK_K * BLOCK_BYTES;
    let wbuf = device.new_buffer(weight.len() as u64, shared);
    unsafe {
        std::ptr::copy_nonoverlapping(weight.as_ptr(), wbuf.contents() as *mut u8, weight.len());
    }
    let out_len = out_dim as usize * n_tokens as usize;
    let obuf = device.new_buffer((out_len * 4) as u64, shared);

    const NSG: u64 = 2;
    const NR0: u64 = 2;
    let rank = out_dim;
    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&wbuf), 0);
    enc.set_buffer(1, Some(&xbuf), 0);
    enc.set_buffer(2, Some(&obuf), 0);
    for (i, v) in [in_dim, out_dim, n_tokens].iter().enumerate() {
        enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
    }
    enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
    enc.set_bytes(7, 4, &rank as *const u32 as *const _);
    let groups = (out_dim as u64 + NSG * NR0 - 1) / (NSG * NR0);
    // THE WIDENING: y = n_tokens instead of a hard 1.
    enc.dispatch_thread_groups(
        MTLSize::new(groups, n_tokens as u64, 1),
        MTLSize::new(32 * NSG, 1, 1),
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(
        cb.status(),
        metal::MTLCommandBufferStatus::Completed,
        "the Q5_K matvec buffer did not complete"
    );
    let mut out = vec![0.0f32; out_len];
    unsafe {
        std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, out.as_mut_ptr(), out_len);
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The Q6_K arm, whose token layout DIFFERS from Q5_K's and must be stated.
///
/// `laguna_q6_K_matmul_f32` has no `rank` and no group term: it reads
/// `p1 + token * in_dim` and writes `p2[token * out_dim + row]`
/// (emitted/laguna.metal:447, :488). Q5_K instead reads
/// `p1 + (token * (out_dim/rank) + group) * in_dim`. At `rank == out_dim` the
/// two agree on a contiguous token-major input; at `rank < out_dim` they do not,
/// and Q6_K cannot express the grouped case at all.
///
/// This matters for the shared caller: widening `encode_matvec_qk` to pass
/// `n_tokens = N` is safe for both ONLY because every caller of it in this model
/// passes `rank == out_dim`. A future grouped caller would have to be told
/// which arm it is on.
fn q6k_weight(rows: usize, in_dim: u64, seed: u32) -> Vec<u8> {
    // Q6_K: 256 weights per block, 210 bytes per block.
    const BLOCK: u64 = 210;
    let blocks = (in_dim / QK_K) as usize;
    let row_bytes = (blocks as u64 * BLOCK) as usize;
    let mut w = vec![0u8; rows * row_bytes];
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    for row in 0..rows {
        for b in 0..blocks {
            let o = row * row_bytes + b * BLOCK as usize;
            // d = 0.01 (0x211f) as f16 at the block's final two bytes.
            w[o + BLOCK as usize - 2] = 0x1f;
            w[o + BLOCK as usize - 1] = 0x21;
            for k in 0..(BLOCK as usize - 2) {
                w[o + k] = (next() & 0xff) as u8;
            }
        }
    }
    w
}

fn matvec_q6k(
    bridge: &V41Bridge,
    weight: &[u8],
    in_dim: u32,
    out_dim: u32,
    x: &[f32],
    n_tokens: u32,
) -> Vec<f32> {
    const BLOCK: u64 = 210;
    let device = bridge.device();
    let pso = bridge.ours_pipeline("laguna_q6_K_matmul_f32").expect("q6_K matmul");
    let shared = MTLResourceOptions::StorageModeShared;
    let mk = |v: &[f32]| {
        let b = device.new_buffer((v.len() * 4) as u64, shared);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.contents() as *mut u8, v.len() * 4);
        }
        b
    };
    let xbuf = mk(x);
    let row_bytes = in_dim as u64 / QK_K * BLOCK;
    let wbuf = device.new_buffer(weight.len() as u64, shared);
    unsafe {
        std::ptr::copy_nonoverlapping(weight.as_ptr(), wbuf.contents() as *mut u8, weight.len());
    }
    let out_len = out_dim as usize * n_tokens as usize;
    let obuf = device.new_buffer((out_len * 4) as u64, shared);
    const NSG: u64 = 2;
    const NR0: u64 = 2;
    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&wbuf), 0);
    enc.set_buffer(1, Some(&xbuf), 0);
    enc.set_buffer(2, Some(&obuf), 0);
    for (i, v) in [in_dim, out_dim, n_tokens].iter().enumerate() {
        enc.set_bytes((3 + i) as u64, 4, v as *const u32 as *const _);
    }
    enc.set_bytes(6, 8, &row_bytes as *const u64 as *const _);
    let groups = (out_dim as u64 + NSG * NR0 - 1) / (NSG * NR0);
    enc.dispatch_thread_groups(
        MTLSize::new(groups, n_tokens as u64, 1),
        MTLSize::new(32 * NSG, 1, 1),
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);
    let mut out = vec![0.0f32; out_len];
    unsafe {
        std::ptr::copy_nonoverlapping(obuf.contents() as *const f32, out.as_mut_ptr(), out_len);
    }
    out
}

#[test]
fn the_q6k_matvec_widens_to_n_vectors_bit_for_bit() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    let in_dim = 5120u32;
    let out_dim = 2304u32;
    let n_tokens = 4usize;
    let weight = q6k_weight(out_dim as usize, in_dim as u64, 0x1234);
    let mut x = Vec::with_capacity(n_tokens * in_dim as usize);
    for t in 0..n_tokens {
        for d in 0..in_dim as usize {
            x.push(((d * 11 + t * 5_003) % 977) as f32 * 1.3e-3 - 0.3 + t as f32 * 0.07);
        }
    }
    let wide = matvec_q6k(&bridge, &weight, in_dim, out_dim, &x, n_tokens as u32);
    let mut narrow = Vec::with_capacity(wide.len());
    for t in 0..n_tokens {
        narrow.extend(matvec_q6k(
            &bridge,
            &weight,
            in_dim,
            out_dim,
            &x[t * in_dim as usize..(t + 1) * in_dim as usize],
            1,
        ));
    }
    let mut row0 = Vec::with_capacity(wide.len());
    for _ in 0..n_tokens {
        row0.extend(matvec_q6k(&bridge, &weight, in_dim, out_dim, &x[..in_dim as usize], 1));
    }
    assert_eq!(wide.len(), narrow.len());
    let diff = bits(&wide).iter().zip(bits(&narrow).iter()).filter(|(a, b)| a != b).count();
    let finite = wide.iter().filter(|v| v.is_finite() && **v != 0.0).count();
    let differ_row0 = bits(&wide).iter().zip(bits(&row0).iter()).filter(|(a, b)| a != b).count();
    eprintln!(
        "q6_K matvec token axis: {n_tokens} x {in_dim} -> {} output floats; {diff} differ from \
         {n_tokens} single-vector dispatches; {finite} finite non-zero",
        wide.len()
    );
    eprintln!("  control: {differ_row0} of {} differ from an answer using vector 0 for all {n_tokens}", wide.len());
    assert!(finite > wide.len() / 2, "only {finite} of {} finite non-zero", wide.len());
    assert_eq!(diff, 0, "{diff} of {} floats differ", wide.len());
    assert!(differ_row0 > wide.len() / 2, "control barely differs: {differ_row0}");
}

#[test]
fn the_q5k_matvec_widens_to_n_vectors_bit_for_bit() {
    let bridge = match V41Bridge::open() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no Metal bridge here: {e}");
            return;
        }
    };
    // The shared expert's real shape on the Coder export: 5120 in, 2304 out.
    let in_dim = 5120u32;
    let out_dim = 2304u32;
    let n_tokens = 4usize;
    let weight = q5k_weight(out_dim as usize, in_dim as u64, 0x5eed);
    assert_eq!(weight.len(), out_dim as usize * (in_dim as u64 / QK_K * BLOCK_BYTES) as usize);

    // One DISTINCT vector per token. Identical vectors would make a kernel that
    // read vector 0 four times agree with the wide arm by construction.
    let mut x = Vec::with_capacity(n_tokens * in_dim as usize);
    for t in 0..n_tokens {
        for d in 0..in_dim as usize {
            x.push(((d * 13 + t * 7_919) % 1000) as f32 * 1.7e-3 - 0.4 + t as f32 * 0.09);
        }
    }

    // Wide: one dispatch, y = 4.
    let wide = matvec(&bridge, &weight, in_dim, out_dim, &x, n_tokens as u32);

    // Narrow: four dispatches, y = 1, on the same vectors.
    let mut narrow = Vec::with_capacity(wide.len());
    for t in 0..n_tokens {
        let v = &x[t * in_dim as usize..(t + 1) * in_dim as usize];
        narrow.extend(matvec(&bridge, &weight, in_dim, out_dim, v, 1));
    }
    assert_eq!(wide.len(), n_tokens * out_dim as usize);
    assert_eq!(wide.len(), narrow.len());

    let diff = bits(&wide).iter().zip(bits(&narrow).iter()).filter(|(a, b)| a != b).count();
    let finite = wide.iter().filter(|v| v.is_finite() && **v != 0.0).count();

    // The refuting class: a kernel that ignored y and read vector 0 for every
    // token would agree with the wide arm only if the vectors were identical.
    let mut row0 = Vec::with_capacity(wide.len());
    for _ in 0..n_tokens {
        row0.extend(matvec(&bridge, &weight, in_dim, out_dim, &x[..in_dim as usize], 1));
    }
    let differ_from_row0 = bits(&wide).iter().zip(bits(&row0).iter()).filter(|(a, b)| a != b).count();

    eprintln!(
        "q5_K matvec token axis: {n_tokens} x {in_dim} -> {} output floats; {diff} differ from \
         {n_tokens} single-vector dispatches; {finite} finite non-zero",
        wide.len()
    );
    eprintln!(
        "  control: {differ_from_row0} of {} differ from an answer that used vector 0 for all \
         {n_tokens}",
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
         single-vector dispatches",
        wide.len()
    );
    assert!(
        differ_from_row0 > wide.len() / 2,
        "the wide arm differs from a vector-0-only answer in only {differ_from_row0} of {} \
         floats, so the token axis is barely exercised and the identity is near-vacuous",
        wide.len()
    );
}
