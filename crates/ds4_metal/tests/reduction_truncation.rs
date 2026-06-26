//! Threadgroup-reduction TRUNCATION gates — the bug class behind 0b5f4720b
//! ("softplus_sqrt threadgroup truncation — root cause of chunk-prefill drift").
//!
//! That bug: a kernel indexed threadgroup-LOCALLY while the host dispatched a
//! single threadgroup sized to the whole buffer, so everything past the first
//! group's lanes silently kept its RAW input. The output was not obviously
//! broken — it looked like "drift", which is why it survived several rounds of
//! misdiagnosis. Every kernel here is audited for the same family:
//!
//!   1. `for (i = tid; i < N; i += tcnt)` partials reduced over a slot count
//!      that disagrees with the real thread count,
//!   2. `for (s = tcnt/2; s > 0; s >>= 1)` — only correct when `tcnt` is a
//!      POWER OF TWO (an odd/non-pow2 `tcnt` silently drops the top element),
//!   3. a fixed `threadgroup float scratch[256]` indexed by `tid` when the
//!      dispatch can exceed 256 threads,
//!   4. a host-side threads-per-threadgroup that does not match the kernel's
//!      reduction assumption.
//!
//! METHOD — exact-integer oracle. Inputs are small integers held in f32, so
//! every product and every partial sum is exactly representable (|x|<=4,
//! |w|<=4 => |term|<=16; <=2048 terms => |sum|<=32768 << 2^24). The GPU's
//! strided+tree reduction and the CPU's sequential sum must therefore agree
//! BIT-FOR-BIT. No tolerance is needed for the pure-sum kernels: a dropped
//! element or an unreduced lane is an exact mismatch, never rounding noise.
//! This is what makes a truncation of a few elements visible at all — with
//! random floats the same defect hides under f32 reassociation noise.
//!
//! SIZES — the awkward ones only: 1, primes, non-powers-of-two, values just
//! above/below 32/256 (simdgroup + scratch[256] boundaries), and >256 so the
//! `tcnt` clamp actually engages.
//!
//! No model / no GGUF: pure synthetic buffers.

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

/// Sizes chosen to break pow2/size assumptions: 1, primes, non-pow2, and the
/// 32 (simdgroup) / 256 (scratch[256] + tcnt clamp) boundaries +/- 1.
const AWKWARD: &[usize] = &[
    1, 2, 3, 5, 7, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 384, 511, 512,
    513, 1000, 1024,
];

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

/// Small INTEGER value in [-4, 4] held exactly in f32 (see METHOD above).
fn ival(s: &mut u64) -> f32 {
    ((lcg(s) % 9) as f32) - 4.0
}

fn ivals(n: usize, s: &mut u64) -> Vec<f32> {
    (0..n).map(|_| ival(s)).collect()
}

/// Pack `vals` into Q8_0 blocks (34 B: f16 scale + 32 int8) with a UNIT scale
/// (f16 1.0 = 0x3C00), so dequant is exactly `q` and the oracle stays integral.
fn q8_unit_bytes(vals: &[i8]) -> Vec<u8> {
    assert!(vals.len() % 32 == 0, "q8 needs a multiple of 32");
    let nblk = vals.len() / 32;
    let mut out = vec![0u8; nblk * 34];
    for b in 0..nblk {
        out[b * 34] = 0x00;
        out[b * 34 + 1] = 0x3C; // f16 1.0, little-endian
        for i in 0..32 {
            out[b * 34 + 2 + i] = vals[b * 32 + i] as u8;
        }
    }
    out
}

fn small_i8(s: &mut u64) -> i8 {
    ((lcg(s) % 9) as i8) - 4
}

// ───────────────────────── ds4_kernel_glm_matvec_f32 ─────────────────────────
// kernel: glm5_metal.rs:59  (scratch[256] + `for (s = tcnt/2; s > 0; s >>= 1)`
//         at :75)
// dispatch: glm5_metal.rs:118 (`while tcnt < 256 && tcnt < d_in`, tg = tcnt)
//
// The dispatch idiom starts tcnt at 1 and only ever doubles, then clamps to
// 256 -> tcnt is ALWAYS a power of two in [1,256], so the tcnt/2 tree is exact
// and scratch[256] cannot overflow. This test pins that invariant: if anyone
// "optimizes" the dispatch to e.g. `tcnt = d_in.min(256)` (non-pow2!), the
// prime/non-pow2 rows below break immediately.

#[test]
fn matvec_f32_exact_at_awkward_d_in() {
    let d = MetalDispatcher::new().expect("metal init");
    let d_out = 3usize;
    for &d_in in AWKWARD {
        let mut s = 0x5EED_0001u64 ^ ((d_in as u64) << 17);
        let x = ivals(d_in, &mut s);
        let w = ivals(d_out * d_in, &mut s);

        let got = d.glm_matvec_f32(&w, &x, d_out).expect("glm_matvec_f32");
        assert_eq!(got.len(), d_out, "d_in={d_in}: out len");

        for r in 0..d_out {
            // Exact integer oracle: any order of summation gives this f32.
            let want: f32 = (0..d_in).map(|k| w[r * d_in + k] * x[k]).sum();
            assert_eq!(
                got[r], want,
                "matvec_f32 truncation: d_in={d_in} row={r} got={} want={} \
                 (non-pow2/oversized tcnt would drop lanes)",
                got[r], want
            );
        }
    }
}

// ───────────────────────── ds4_kernel_glm_matvec_q8_0 ────────────────────────
// kernel: glm5_metal.rs:994 (scratch[256] + tcnt/2 tree at :1020; BLOCK-strided
//         loop `for (b = lid; b < n_blk; b += tcnt)`)
// dispatch: glm5_metal.rs:1134 (`while tcnt < 256 && tcnt < n_blk`)
//
// Here the strided loop walks n_blk = d_in/32 BLOCKS, not elements, so the
// interesting awkward sizes are awkward *block counts* (1, 3, 5, 7, 17, 257...).

#[test]
fn matvec_q8_0_exact_at_awkward_block_counts() {
    let d = MetalDispatcher::new().expect("metal init");
    let d_out = 3usize;
    // Awkward n_blk: 1, primes, non-pow2, and across the 256 tcnt clamp.
    for &n_blk in &[
        1usize, 2, 3, 5, 7, 9, 17, 31, 32, 33, 63, 65, 127, 255, 256, 257, 300,
    ] {
        let d_in = n_blk * 32;
        let mut s = 0x5EED_0002u64 ^ ((n_blk as u64) << 17);
        let x = ivals(d_in, &mut s);
        let q: Vec<i8> = (0..d_out * d_in).map(|_| small_i8(&mut s)).collect();
        let w_bytes = q8_unit_bytes(&q);

        let got = d
            .glm_matvec_q8_0(&w_bytes, &x, d_out)
            .expect("glm_matvec_q8_0");
        assert_eq!(got.len(), d_out, "n_blk={n_blk}: out len");

        for r in 0..d_out {
            // Unit f16 scale => dequant(q) == q exactly.
            let want: f32 = (0..d_in).map(|k| (q[r * d_in + k] as f32) * x[k]).sum();
            assert_eq!(
                got[r], want,
                "matvec_q8_0 truncation: n_blk={n_blk} (d_in={d_in}) row={r} \
                 got={} want={}",
                got[r], want
            );
        }
    }
}

// ───────────────────────── ds4_kernel_glm_rms_norm ───────────────────────────
// kernel: glm5_metal.rs:3583 (scratch[256] + tcnt/2 tree at :3596, over the sum
//         of squares)
// dispatch: glm5_metal.rs:3683 (`while tcnt < 256 && tcnt < dim`)
//
// A truncated sum-of-squares yields a too-small `ss` -> a too-LARGE norm_scale:
// output uniformly scaled up. That is exactly the "looks like drift, not like a
// crash" signature. `ss` itself is exact-integer; only the rsqrt is tolerance-
// bound, so a genuine dropped term (>= 1 unit of ss) dwarfs the 1-ULP floor.

#[test]
fn rms_norm_matches_cpu_at_awkward_dim() {
    let d = MetalDispatcher::new().expect("metal init");
    let eps = 1e-6f32;
    for &dim in AWKWARD {
        let mut s = 0x5EED_0003u64 ^ ((dim as u64) << 17);
        // Non-zero x so ss > 0 even at dim=1.
        let x: Vec<f32> = (0..dim).map(|_| ival(&mut s) + 5.0).collect();
        let gamma = ivals(dim, &mut s);

        let got = d.glm_rms_norm(&x, &gamma, eps).expect("glm_rms_norm");
        assert_eq!(got.len(), dim, "dim={dim}: out len");

        let ss: f32 = x.iter().map(|v| v * v).sum(); // exact
        let inv = 1.0f32 / (ss / dim as f32 + eps).sqrt();
        for i in 0..dim {
            let want = x[i] * inv * gamma[i];
            let err = (got[i] - want).abs() / (want.abs() + 1e-6);
            assert!(
                err < 1e-5,
                "rms_norm truncation: dim={dim} i={i} got={} want={} rel={err:.3e} \
                 (a dropped lane shrinks ss -> inflates the norm scale)",
                got[i],
                want
            );
        }
    }
}

// ─────────────────────── ds4_kernel_glm_rms_norm_rows ────────────────────────
// kernel: glm5_metal.rs:3631 (per-row scratch[256] + tcnt/2 tree at :3649)
// dispatch: glm5_metal.rs:3727 (`while tcnt < 256 && tcnt < dim`, 1 tg per row)
//
// Batched twin of the above. Documented as bit-identical to looping the single-
// row kernel, so this asserts BOTH the reduction and that equivalence.

#[test]
fn rms_norm_rows_matches_single_row_at_awkward_dim() {
    let d = MetalDispatcher::new().expect("metal init");
    let eps = 1e-6f32;
    let rows = 3usize;
    for &dim in &[1usize, 3, 7, 17, 31, 33, 63, 127, 255, 257, 300, 513, 1000] {
        let mut s = 0x5EED_0004u64 ^ ((dim as u64) << 17);
        let x: Vec<f32> = (0..rows * dim).map(|_| ival(&mut s) + 5.0).collect();
        let gamma = ivals(dim, &mut s);

        let got = d
            .glm_rms_norm_rows(&x, &gamma, rows, dim, eps)
            .expect("glm_rms_norm_rows");
        assert_eq!(got.len(), rows * dim, "dim={dim}: out len");

        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let want_row = d.glm_rms_norm(row, &gamma, eps).expect("glm_rms_norm");
            for i in 0..dim {
                assert_eq!(
                    got[r * dim + i],
                    want_row[i],
                    "rms_norm_rows != single-row: dim={dim} row={r} i={i}"
                );
            }
        }
    }
}

// ────────────────── ds4_kernel_glm_absorb_q8_0 (FLAGGED SUSPECT) ─────────────
// kernel:   glm5_metal.rs:1875 (`threadgroup float scratch[256]`,
//           `for (l = lid; l < kv_lora; l += tcnt)`, `for (s = tcnt/2; ...)`)
// dispatch: deferred.rs:3984  (`while tcnt < 256 && tcnt < kv_lora`, tg = tcnt)
//
// AUDIT RESULT: the dispatch cannot produce a non-pow2 tcnt (it starts at 1 and
// only doubles) and cannot exceed 256 (`.min(256)`), so the tcnt/2 tree is exact
// and scratch[256] is never overrun -- for EVERY reachable kv_lora, including
// kv_lora > 256 (tcnt saturates at 256 and the strided loop covers the rest).
// These rows pin that conclusion at the sizes that would expose either failure.

#[test]
fn absorb_q8_0_exact_at_awkward_kv_lora() {
    let d = MetalDispatcher::new().expect("metal init");
    let out_dim = 32usize; // keeps nh*kv_lora*out_dim a multiple of 32 for Q8_0
    let n_kv = 3usize;
    let nh = 1usize;

    for &kv_lora in AWKWARD {
        let mut s = 0x5EED_0005u64 ^ ((kv_lora as u64) << 17);
        let latent = ivals(n_kv * kv_lora, &mut s);
        // w laid out [h][l][d] => s_dd=1 (over o=d), s_l=out_dim, s_hh=kv_lora*out_dim
        let q: Vec<i8> = (0..nh * kv_lora * out_dim)
            .map(|_| small_i8(&mut s))
            .collect();
        let w_bytes = q8_unit_bytes(&q);

        let got = {
            let sc = d.batch_scope();
            let lat = sc.upload_f32(&latent);
            let o = sc
                .encode_glm_absorb_q8_0(
                    &w_bytes,
                    &lat,
                    kv_lora,
                    out_dim,
                    n_kv,
                    nh,
                    1,                 // s_dd
                    out_dim,           // s_l
                    kv_lora * out_dim, // s_hh
                )
                .expect("encode_glm_absorb_q8_0");
            sc.flush_and_read(&o)
        };
        assert_eq!(got.len(), nh * n_kv * out_dim, "kv_lora={kv_lora}: out len");

        // Oracle: out[(h*n_kv + t)*out_dim + o] = sum_l w[h][l][o] * latent[t][l]
        // (encode_glm_absorb_q8_0 binds out_stride=n_kv, out_base=0, lat_base=0).
        for t in 0..n_kv {
            for o in 0..out_dim {
                let want: f32 = (0..kv_lora)
                    .map(|l| (q[l * out_dim + o] as f32) * latent[t * kv_lora + l])
                    .sum();
                let idx = t * out_dim + o;
                assert_eq!(
                    got[idx], want,
                    "absorb_q8_0 truncation: kv_lora={kv_lora} t={t} o={o} \
                     got={} want={}",
                    got[idx], want
                );
            }
        }
    }
}

/// Multi-head absorb: `hh` only enters via `s_hh` (weights) and `out_stride`
/// (output), so a head-indexing slip shows up as heads colliding on one output
/// region (tail left at zero) rather than as a reduction error. Distinct failure
/// mode from the tcnt tree above -- worth its own row.
#[test]
fn absorb_q8_0_multi_head_exact() {
    let d = MetalDispatcher::new().expect("metal init");
    let out_dim = 32usize;
    let n_kv = 3usize;
    let nh = 4usize;

    for &kv_lora in &[1usize, 3, 17, 33, 255, 257, 512] {
        let mut s = 0x5EED_0006u64 ^ ((kv_lora as u64) << 17);
        let latent = ivals(n_kv * kv_lora, &mut s);
        let q: Vec<i8> = (0..nh * kv_lora * out_dim)
            .map(|_| small_i8(&mut s))
            .collect();
        let w_bytes = q8_unit_bytes(&q);

        let got = {
            let sc = d.batch_scope();
            let lat = sc.upload_f32(&latent);
            let o = sc
                .encode_glm_absorb_q8_0(
                    &w_bytes,
                    &lat,
                    kv_lora,
                    out_dim,
                    n_kv,
                    nh,
                    1,
                    out_dim,
                    kv_lora * out_dim,
                )
                .expect("encode_glm_absorb_q8_0");
            sc.flush_and_read(&o)
        };
        assert_eq!(got.len(), nh * n_kv * out_dim);

        for h in 0..nh {
            for t in 0..n_kv {
                for o in 0..out_dim {
                    let want: f32 = (0..kv_lora)
                        .map(|l| {
                            (q[h * kv_lora * out_dim + l * out_dim + o] as f32)
                                * latent[t * kv_lora + l]
                        })
                        .sum();
                    let idx = (h * n_kv + t) * out_dim + o;
                    assert_eq!(
                        got[idx], want,
                        "absorb_q8_0 multi-head: kv_lora={kv_lora} h={h} t={t} o={o} \
                         got={} want={}",
                        got[idx], want
                    );
                }
            }
        }
    }
}

// ───────────── softplus_sqrt — the 0b5f4720b bug shape, other entry point ─────
// The BatchScope::softplus_sqrt path (deferred.rs:10509) was fixed by 0b5f4720b
// (tile into <= maxThreadsPerThreadgroup chunks). Its sibling
// `MetalState::softplus_sqrt_impl` (macos.rs:4130), reached through the PUBLIC
// `ds4_engine::dispatch::KernelDispatcher::softplus_sqrt` trait method, still
// dispatches ONE threadgroup of ne0_4 = len/4 threads (macos.rs:4154):
//
//     enc.dispatch_threads(MTLSize::new(ne0_4,1,1), MTLSize::new(ne0_4,1,1));
//
// -- i.e. grid == threadgroup, the exact pre-fix shape. Today's callers only
// pass n_experts (256 -> ne0_4 = 64, one valid group), so it is latent; the
// method takes an arbitrary-length slice and has no length guard.
//
// The oracle here is CHUNK-INVARIANCE, not a formula: softplus_sqrt is
// ELEMENTWISE, so computing it over a big buffer must equal computing it over
// slices of that buffer. This needs no knowledge of which softplus variant the
// kernel implements, and it is precisely the property truncation destroys (the
// tail keeps raw/unwritten values).

#[test]
fn softplus_sqrt_is_chunk_invariant_on_large_buffers() {
    use ds4_engine::dispatch::KernelDispatcher;

    let d = MetalDispatcher::new().expect("metal init");
    let mut s = 0x5EED_0007u64;
    // len % 4 == 0 (float4 lanes). 16384 -> ne0_4 = 4096, far over any Metal
    // maxTotalThreadsPerThreadgroup (<= 1024) -> only the first group can run.
    let n = 16384usize;
    let x: Vec<f32> = (0..n).map(|_| ival(&mut s)).collect();

    let whole = KernelDispatcher::softplus_sqrt(&d, &x);
    assert_eq!(whole.len(), n, "softplus_sqrt: out len");

    // Reference: 256-element slices -> ne0_4 = 64, always a single valid group.
    let mut chunked = Vec::with_capacity(n);
    for c in x.chunks(256) {
        chunked.extend_from_slice(&KernelDispatcher::softplus_sqrt(&d, c));
    }
    assert_eq!(chunked.len(), n);

    let mut first_bad = None;
    for i in 0..n {
        if (whole[i] - chunked[i]).abs() > 1e-5 {
            first_bad = Some(i);
            break;
        }
    }
    assert!(
        first_bad.is_none(),
        "softplus_sqrt truncation on a large buffer: first divergence at i={} \
         (whole={:?} chunked={:?}). macos.rs:4154 dispatches grid==threadgroup \
         (ne0_4={}), so lanes past maxThreadsPerThreadgroup never run and keep \
         RAW logits -- the same defect 0b5f4720b fixed in BatchScope.",
        first_bad.unwrap(),
        whole.get(first_bad.unwrap()),
        chunked.get(first_bad.unwrap()),
        n / 4,
    );
}

/// Sweep the boundary: find the length at which the single-group dispatch stops
/// covering the buffer. Every length must be self-consistent with its own 256-
/// element chunking. Lengths straddle ne0_4 = 256 / 1024 (the plausible
/// maxTotalThreadsPerThreadgroup values).
#[test]
fn softplus_sqrt_chunk_invariant_across_lengths() {
    use ds4_engine::dispatch::KernelDispatcher;

    let d = MetalDispatcher::new().expect("metal init");
    // ne0_4 = len/4: 1024 -> 256, 4096 -> 1024, 4100 -> 1025 (first over 1024).
    for &n in &[4usize, 256, 1024, 1028, 4092, 4096, 4100, 8192, 20000] {
        let mut s = 0x5EED_0008u64 ^ ((n as u64) << 17);
        let x: Vec<f32> = (0..n).map(|_| ival(&mut s)).collect();

        let whole = KernelDispatcher::softplus_sqrt(&d, &x);
        assert_eq!(whole.len(), n, "n={n}: out len");

        let mut chunked = Vec::with_capacity(n);
        for c in x.chunks(256) {
            chunked.extend_from_slice(&KernelDispatcher::softplus_sqrt(&d, c));
        }
        for i in 0..n {
            assert!(
                (whole[i] - chunked[i]).abs() < 1e-5,
                "softplus_sqrt not chunk-invariant: n={n} (ne0_4={}) i={i} \
                 whole={} chunked={}",
                n / 4,
                whole[i],
                chunked[i]
            );
        }
    }
}

// ───────────────────── ds4_kernel_glm_group_select ───────────────────────────
// kernel: glm5_metal.rs:1979. Fixed threadgroup arrays orig/scores/taken[256]
// (guarded: `ensure!(n <= 256)`), gscore/keep[64] (guarded: `n_group <= 64`),
// and per-thread `int li[16]; float lo[16]` (glm5_metal.rs:2024) indexed by
// `k < top_k` -- for which the ONLY guard is `top_k <= n` (n up to 256).
// dispatch: glm5_metal.rs:2098 -> 1 threadgroup x 256 threads (tcnt = 256).
//
// top_k <= 16 is therefore the real precondition. These rows stay inside it and
// pin selection/normalization; see the report for the missing `top_k <= 16`
// guard (top_k=8 in GLM-5.2, so it is latent, not live).

#[test]
fn group_select_matches_cpu_at_top_k_boundary() {
    let d = MetalDispatcher::new().expect("metal init");
    let n = 256usize;
    // 16 == the li[16]/lo[16] capacity: the largest currently-safe top_k.
    for &top_k in &[1usize, 2, 6, 8, 15, 16] {
        // Gates are a permutation (37 is coprime with 256 => bijective) scaled to
        // [-2.56, 2.56]: distinct, WELL-SEPARATED scores (min sigmoid gap ~1.4e-3,
        // far above any GPU-vs-CPU rounding). Near-ties would let the two sides
        // disagree on rank for legitimate float reasons and make this test flaky
        // instead of diagnostic, so bias is held at 0 and separation is by design.
        let gates: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % n) as f32) * 0.02 - 2.56)
            .collect();
        let e_bias: Vec<f32> = vec![0.0; n];

        let (inds, sel) = d
            .glm_group_select(&gates, &e_bias, top_k, 1, 1, 1.0, false)
            .expect("glm_group_select");

        assert_eq!(inds.len(), top_k, "top_k={top_k}: inds len");
        assert_eq!(sel.len(), top_k, "top_k={top_k}: sel len");

        // Oracle: score = sigmoid(gate) + bias; take top_k by score, then the
        // kernel emits them sorted ASCENDING by expert index.
        let scores: Vec<f32> = (0..n)
            .map(|i| 1.0 / (1.0 + (-gates[i]).exp()) + e_bias[i])
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
        let mut want: Vec<usize> = order[..top_k].to_vec();
        want.sort_unstable();

        assert_eq!(
            inds, want,
            "group_select picked the wrong experts: top_k={top_k} got={inds:?} want={want:?}"
        );
        // norm_topk_prob=false, scaling=1.0 => sel == sigmoid(gate) of the picks.
        for (j, &e) in inds.iter().enumerate() {
            let want_s = 1.0f32 / (1.0 + (-gates[e]).exp());
            assert!(
                (sel[j] - want_s).abs() < 1e-5,
                "group_select weight: top_k={top_k} j={j} e={e} got={} want={want_s}",
                sel[j]
            );
        }
    }
}
