//! GLM-5.2 (`glm-dsa`) Phase 2 — Metal/GPU kernels for the GLM-specific deltas.
//!
//! GLM-5.2 is a DeepSeek-V3.2 sibling and ds4_metal already implements the
//! DeepSeek-V4-Flash superset, so most ops (RMS norm, MLA projections, MoE
//! expert matvecs, output proj) reuse the existing generic Metal primitives
//! (`MetalState::rms_norm_impl`, `matvec_f32_impl`). This module adds the two
//! SMALL GLM-specific kernels that the V4 path does NOT provide:
//!
//!   1. **Interleaved RoPE** (`traditional=True`): rotates pairs
//!      `(v[2i], v[2i+1])` by `pos * θ^(-2i/dim)`. The V4 `rope_tail` is the
//!      split-half (Neox) convention `(v[i], v[i+d/2])`, so GLM needs its own.
//!      Used by both the main MLA `q_pe`/`k_pe` and the DSA indexer. θ=8e6 in
//!      production (passed as a kernel arg, so any θ works).
//!
//!   2. **Sigmoid MoE router scoring**: `sigmoid(logits) (+ bias)`. The
//!      elementwise half of `group_expert_select` (noaux_tc); the top-k group
//!      select + normalize + routed-scale stay on CPU (tiny reductions over
//!      256 experts — not worth a GPU round-trip, and exact-set parity is
//!      cleaner host-side).
//!
//! Each kernel is validated kernel-by-kernel against the `ds4_engine::glm5_ref`
//! CPU oracle (the same role antirez C plays for DS4) by
//! `tests/glm5_metal_parity.rs`, on small GLM-shaped inputs — no 226 GB model.
//!
//! Inline-MSL OnceLock pattern, identical to `ensure_touch_u8_stride_pipeline`,
//! so these kernels don't depend on the emitted/bridge libraries.

#![cfg(target_os = "macos")]

use anyhow::Result;

use crate::macos::{new_input_buffer, new_output_buffer, read_buffer, MetalState};

/// ONE body, two instantiations: the runtime-dim kernel and its function-constant twin.
/// Kept as a single template deliberately — two copies of a 60-line GEMM WILL drift, and a
/// drifted specialization would still compile and still produce plausible numbers.
/// `{PRELUDE}` / `{SUFFIX}` / `{DIMDECL}` / `{DIN}` / `{DOUT}` are the only differences.
/// 64-ROW twin of [`MM_Q4K_TMPL`]. Each threadgroup covers 64 activation rows instead of 32,
/// so HALF as many threadgroups stage and re-read the shared weight tile.
///
/// ⚠⚠ MECHANISM CORRECTED. This was originally justified as DEQUANT amortization (128 FLOP per
/// dequant instead of 64). That explanation is WRONG: the 64-row twin of the f16 kernel, which
/// has NO dequant at all, wins by the SAME 1.11-1.13x (see `F16MM64_TMPL`). The win is the
/// halved weight-tile staging/re-read traffic, which both variants share. Dequant amortization
/// contributes little or nothing on top.
///
/// ⚠ The win is NOT monotonic in rows — see the guard in `encode_glm_matmul_qk`.
///
/// Derived from the 32-row template by mechanical edits, each asserted unique at generation
/// time. The per-output accumulation ORDER is unchanged (same k order, same fragment order),
/// so it MUST be bit-identical to the 32-row kernel — which is also the drift check: a
/// mistyped dequant would show up as differing outputs, not as a silent divergence.
///
/// Threadgroup memory: sa 2048 + sb 2048 halves = 8 KB (the 32-row twin uses 6 KB).
/// ⚠ Register pressure is the risk: mc[16] holds 32 floats/lane against the 32-row kernel's 16.
/// The earlier 64x64 f32 `T64` variant LOST to spilling. Check maxTotalThreadsPerThreadgroup.
/// DEQUANT-OPTIMISED 64-row Q4_K GEMM, ported from ggml-metal after PINNING their kernel at
/// 13.67 TFLOPS vs our 9.94 at the same shape (test-backend-ops). Their INNER MATMUL LOOP is
/// byte-for-byte the same shape as ours (NR0=64, NR1=32, NK=32, ma[4]/mb[2]/mc[8]), so the
/// 1.375x cannot come from the matrix math — it is in the dequant/staging path. Differences
/// ported here:
///   1. mask chosen ONCE + the >>4 folded into the scale (d/16), so each element costs one
///      `&` instead of a select plus a shift. Exact: (q & 0xF0) == 16*(q>>4) and *0.0625f is
///      an exact power-of-two scale in f32 => BIT-IDENTICAL.
///   2. full unroll of the staging and simdgroup loops (their FOR_UNROLL).
///   3. dequant hoisted ABOVE the threadgroup_barrier: decode into registers, barrier, then
///      commit to threadgroup memory, so global loads overlap other simdgroups' compute.
const MM64D_Q4K_TMPL: &str = "#include <metal_stdlib>\n\
using namespace metal;\n\
{PRELUDE}kernel void ds4_kernel_glm_matmul_q4_k_mm{SUFFIX}(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const {XTYPE} *x   [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
{DIMDECL}        uint3  tgpig [[threadgroup_position_in_grid]],\n\
        ushort tiitg [[thread_index_in_threadgroup]],\n\
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    threadgroup half sa[2048];\n\
{TGPAD}
    threadgroup half sb[2048];\n\
    const uint r0 = tgpig.y * 64u;\n\
    const uint r1 = tgpig.x * 64u;\n\
    const uint n_blk = {DIN} / 256u;\n\
    const ushort lr0 = tiitg / 2u;\n\
    const ushort il0 = tiitg % 2u;\n\
    const ushort lr1 = tiitg / 4u;\n\
    const ushort iy  = 8u * (tiitg % 4u);\n\
    /* Row base is LOOP-INVARIANT: hoist it. It was recomputed as a 64-bit multiply chain on\n\
       every k-step (80 times at d_in=2560). ggml computes the block pointer once and advances\n\
       it incrementally for the same reason. */\n\
    device const uchar *wrow = w + (ulong)(r0 + lr0) * (ulong)n_blk * 144ul;\n\
    simdgroup_float8x8 mc[16];\n\
    for (short i = 0; i < 16; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);\n\
    for (uint loop_k = 0u; loop_k < {DIN}; loop_k += 32u) {\n\
        /* DEQUANT BEFORE THE BARRIER (ggml order): decode into registers first so the global\n\
           loads and nibble math overlap with other simdgroups still finishing the previous\n\
           iteration, then barrier, then commit to threadgroup memory. */\n\
        half tmpa[16];\n\
        {\n\
            const uint kk = loop_k + 16u * il0;\n\
            const uint b = kk / 256u;\n\
            const uint j = kk % 256u;\n\
            const uint isb = j / 32u;\n\
            const uint within = j % 32u;\n\
            device const uchar *blk = wrow + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort dm = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float dd = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(dm);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            const float dl = dd * (float)sc;\n\
            const float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            const uint hi = isb & 1u;\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            /* ggml trick: choose the mask ONCE and fold the >>4 into the scale.\n\
               (q & 0xF0) == 16*(q>>4) exactly and *0.0625f is an exact power-of-two scale,\n\
               so this is BIT-IDENTICAL while dropping a select and a shift per element. */\n\
            const ushort nmask = (hi == 0u) ? (ushort)0x0Fu : (ushort)0xF0u;\n\
            const float dlm = (hi == 0u) ? dl : dl * 0.0625f;\n\
            #pragma clang loop unroll(full)\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                tmpa[i] = (half)(dlm * (float)(q[within + i] & nmask) - ml);\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        {\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            #pragma clang loop unroll(full)\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                const ushort sx = 2u * il0 + i / 8u;\n\
                const ushort ly = i % 8u;\n\
                const ushort ib = 8u * sx + sy;\n\
                sa[64u * ib + 8u * ly + lx] = tmpa[i];\n\
            }\n\
        }\n\
        /* 64 activation rows over 128 threads = TWO passes (the 32-row twin needs one).\n\
           Row-fragment index now spans 0..7, so the block stride is 8*sx+sy, not 4*sx+sy. */\n\
        for (ushort pass = 0; pass < 2u; pass++) {\n\
            const ushort row = lr1 + 32u * pass;\n\
            const ushort sx = tiitg % 4u;\n\
            const ushort sy = row / 8u;\n\
            const ushort ly = row % 8u;\n\
            const ushort ib = 8u * sx + sy;\n\
            device const {XTYPE} *yp = x + (ulong)(r1 + row) * (ulong){DIN} + loop_k + iy;\n\
            /* VECTORIZED activation staging (ggml stores a 2x4 in one go). 8 scalar\n\
               load+convert+store triples become 2 float4 loads and 2 half4 stores — same\n\
               addresses, same conversions, so BIT-IDENTICAL; only the instruction count\n\
               changes. `iy` is a multiple of 8 floats and 8*ly a multiple of 8 halves, so\n\
               both sides are naturally aligned. This is the same instruction-bound trap that\n\
               cost 1.31-1.37x in the attention staging loop. */\n\
            const float4 y0 = *((device const float4 *)(yp));\n\
            const float4 y1 = *((device const float4 *)(yp + 4));\n\
            threadgroup half4 *sbd = (threadgroup half4 *)(sb + 64u * ib + 8u * ly);\n\
            sbd[0] = half4((half)y0.x, (half)y0.y, (half)y0.z, (half)y0.w);\n\
            sbd[1] = half4((half)y1.x, (half)y1.y, (half)y1.z, (half)y1.w);\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        threadgroup const half *lsma = sa + 4u * 64u * (sgitg % 2u);\n\
        threadgroup const half *lsmb = sb + 4u * 64u * (sgitg / 2u);\n\
        #pragma clang loop unroll(full)\n\
        for (short ik = 0; ik < 4; ik++) {\n\
            simdgroup_half8x8 ma[4], mbv[4];\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            #pragma clang loop unroll(full)\n\
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(mbv[i], lsmb + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            #pragma clang loop unroll(full)\n\
            for (short i = 0; i < 16; i++) simdgroup_multiply_accumulate(mc[i], mbv[i/4], ma[i%4], mc[i]);\n\
            lsma += 8 * 64;\n\
            lsmb += 8 * 64;\n\
        }\n\
    }\n\
    device float *C = out + (ulong)(r0 + 32u * (sgitg & 1u))\n\
                    + (ulong)(r1 + 32u * (sgitg >> 1)) * (ulong){DOUT};\n\
    for (short i = 0; i < 16; i++)\n\
        simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong){DOUT} * (i / 4), {DOUT}, 0, false);\n\
}\n";

const MM64_Q4K_TMPL: &str = "#include <metal_stdlib>\n\
using namespace metal;\n\
{PRELUDE}kernel void ds4_kernel_glm_matmul_q4_k_mm{SUFFIX}(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const {XTYPE} *x   [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
{DIMDECL}        uint3  tgpig [[threadgroup_position_in_grid]],\n\
        ushort tiitg [[thread_index_in_threadgroup]],\n\
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    threadgroup half sa[2048];\n\
    threadgroup half sb[2048];\n\
    const uint r0 = tgpig.y * 64u;\n\
    const uint r1 = tgpig.x * 64u;\n\
    const uint n_blk = {DIN} / 256u;\n\
    const ushort lr0 = tiitg / 2u;\n\
    const ushort il0 = tiitg % 2u;\n\
    const ushort lr1 = tiitg / 4u;\n\
    const ushort iy  = 8u * (tiitg % 4u);\n\
    simdgroup_float8x8 mc[16];\n\
    for (short i = 0; i < 16; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);\n\
    for (uint loop_k = 0u; loop_k < {DIN}; loop_k += 32u) {\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        {\n\
            const uint kk = loop_k + 16u * il0;\n\
            const uint b = kk / 256u;\n\
            const uint j = kk % 256u;\n\
            const uint isb = j / 32u;\n\
            const uint within = j % 32u;\n\
            device const uchar *blk = w + (ulong)(r0 + lr0) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort dm = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float dd = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(dm);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            const float dl = dd * (float)sc;\n\
            const float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            const uint hi = isb & 1u;\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                const uint nib = (hi == 0u) ? (uint)(q[within + i] & 0xFu) : (uint)(q[within + i] >> 4);\n\
                const half v = (half)(dl * (float)nib - ml);\n\
                const ushort sx = 2u * il0 + i / 8u;\n\
                const ushort ly = i % 8u;\n\
                const ushort ib = 8u * sx + sy;\n\
                sa[64u * ib + 8u * ly + lx] = v;\n\
            }\n\
        }\n\
        /* 64 activation rows over 128 threads = TWO passes (the 32-row twin needs one).\n\
           Row-fragment index now spans 0..7, so the block stride is 8*sx+sy, not 4*sx+sy. */\n\
        for (ushort pass = 0; pass < 2u; pass++) {\n\
            const ushort row = lr1 + 32u * pass;\n\
            const ushort sx = tiitg % 4u;\n\
            const ushort sy = row / 8u;\n\
            const ushort ly = row % 8u;\n\
            const ushort ib = 8u * sx + sy;\n\
            device const {XTYPE} *yp = x + (ulong)(r1 + row) * (ulong){DIN} + loop_k + iy;\n\
            for (ushort i = 0; i < 8u; i++) sb[64u * ib + 8u * ly + i] = (half)yp[i];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        threadgroup const half *lsma = sa + 4u * 64u * (sgitg % 2u);\n\
        threadgroup const half *lsmb = sb + 4u * 64u * (sgitg / 2u);\n\
        for (short ik = 0; ik < 4; ik++) {\n\
            simdgroup_half8x8 ma[4], mbv[4];\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(mbv[i], lsmb + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 16; i++) simdgroup_multiply_accumulate(mc[i], mbv[i/4], ma[i%4], mc[i]);\n\
            lsma += 8 * 64;\n\
            lsmb += 8 * 64;\n\
        }\n\
    }\n\
    device float *C = out + (ulong)(r0 + 32u * (sgitg & 1u))\n\
                    + (ulong)(r1 + 32u * (sgitg >> 1)) * (ulong){DOUT};\n\
    for (short i = 0; i < 16; i++)\n\
        simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong){DOUT} * (i / 4), {DOUT}, 0, false);\n\
}\n";

const MM_Q4K_TMPL: &str = "#include <metal_stdlib>\n\
using namespace metal;\n\
{PRELUDE}kernel void ds4_kernel_glm_matmul_q4_k_mm{SUFFIX}(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const {XTYPE} *x   [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
{DIMDECL}        uint3  tgpig [[threadgroup_position_in_grid]],\n\
        ushort tiitg [[thread_index_in_threadgroup]],\n\
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    threadgroup half sa[2048];\n\
    threadgroup half sb[1024];\n\
    const uint r0 = tgpig.y * 64u;\n\
    const uint r1 = tgpig.x * 32u;\n\
    const uint n_blk = {DIN} / 256u;\n\
    const ushort lr0 = tiitg / 2u;\n\
    const ushort il0 = tiitg % 2u;\n\
    const ushort lr1 = tiitg / 4u;\n\
    const ushort iy  = 8u * (tiitg % 4u);\n\
    simdgroup_float8x8 mc[8];\n\
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);\n\
    for (uint loop_k = 0u; loop_k < {DIN}; loop_k += 32u) {\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        {\n\
            const uint kk = loop_k + 16u * il0;\n\
            const uint b = kk / 256u;\n\
            const uint j = kk % 256u;\n\
            const uint isb = j / 32u;\n\
            const uint within = j % 32u;\n\
            device const uchar *blk = w + (ulong)(r0 + lr0) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort dm = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float dd = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(dm);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            const float dl = dd * (float)sc;\n\
            const float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            const uint hi = isb & 1u;\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                const uint nib = (hi == 0u) ? (uint)(q[within + i] & 0xFu) : (uint)(q[within + i] >> 4);\n\
                const half v = (half)(dl * (float)nib - ml);\n\
                const ushort sx = 2u * il0 + i / 8u;\n\
                const ushort ly = i % 8u;\n\
                const ushort ib = 8u * sx + sy;\n\
                sa[64u * ib + 8u * ly + lx] = v;\n\
            }\n\
        }\n\
        {\n\
            const ushort sx = tiitg % 4u;\n\
            const ushort sy = lr1 / 8u;\n\
            const ushort ly = lr1 % 8u;\n\
            const ushort ib = 4u * sx + sy;\n\
            device const {XTYPE} *yp = x + (ulong)(r1 + lr1) * (ulong){DIN} + loop_k + iy;\n\
            for (ushort i = 0; i < 8u; i++) sb[64u * ib + 8u * ly + i] = (half)yp[i];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        threadgroup const half *lsma = sa + 4u * 64u * (sgitg % 2u);\n\
        threadgroup const half *lsmb = sb + 2u * 64u * (sgitg / 2u);\n\
        for (short ik = 0; ik < 4; ik++) {\n\
            simdgroup_half8x8 ma[4], mbv[2];\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 2; i++) simdgroup_load(mbv[i], lsmb + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mbv[i/4], ma[i%4], mc[i]);\n\
            lsma += 8 * 64;\n\
            lsmb += 4 * 64;\n\
        }\n\
    }\n\
    device float *C = out + (ulong)(r0 + 32u * (sgitg & 1u))\n\
                    + (ulong)(r1 + 16u * (sgitg >> 1)) * (ulong){DOUT};\n\
    for (short i = 0; i < 8; i++)\n\
        simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong){DOUT} * (i / 4), {DOUT}, 0, false);\n\
}\n";

/// f16-weight `mm` GEMM (no dequant — Q6_K was decoded once per tensor at load time).
const F16MM_TMPL: &str = "#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_f16_mm{SUFFIX}(\n\
        device const half  *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint3  tgpig [[threadgroup_position_in_grid]],\n\
        ushort tiitg [[thread_index_in_threadgroup]],\n\
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    threadgroup half sa[2048];\n\
    threadgroup half sb[1024];\n\
    const uint r0 = tgpig.y * 64u;\n\
    const uint r1 = tgpig.x * 32u;\n\
    const ushort lr0 = tiitg / 2u;\n\
    const ushort il0 = tiitg % 2u;\n\
    const ushort lr1 = tiitg / 4u;\n\
    const ushort iy  = 8u * (tiitg % 4u);\n\
    simdgroup_float8x8 mc[8];\n\
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);\n\
    for (uint loop_k = 0u; loop_k < d_in; loop_k += 32u) {\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        {\n\
            /* Weights are already f16: stage 16 consecutive K values straight into the
               8x8-interleaved tile. This is the whole point — the Q6_K decode that used to
               run here, once per output tile, now runs once per tensor at load time. */\n\
            device const half *arow = w + (ulong)(r0 + lr0) * (ulong)d_in + loop_k + 16u * il0;\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                const half v = arow[i];\n\
                const ushort sx = 2u * il0 + i / 8u;\n\
                const ushort ly = i % 8u;\n\
                const ushort ib = 8u * sx + sy;\n\
                sa[64u * ib + 8u * ly + lx] = v;\n\
            }\n\
        }\n\
        {\n\
            const ushort sx = tiitg % 4u;\n\
            const ushort sy = lr1 / 8u;\n\
            const ushort ly = lr1 % 8u;\n\
            const ushort ib = 4u * sx + sy;\n\
            device const float *yp = x + (ulong)(r1 + lr1) * (ulong)d_in + loop_k + iy;\n\
            for (ushort i = 0; i < 8u; i++) sb[64u * ib + 8u * ly + i] = (half)yp[i];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        threadgroup const half *lsma = sa + 4u * 64u * (sgitg % 2u);\n\
        threadgroup const half *lsmb = sb + 2u * 64u * (sgitg / 2u);\n\
        for (short ik = 0; ik < 4; ik++) {\n\
            simdgroup_half8x8 ma[4], mbv[2];\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 2; i++) simdgroup_load(mbv[i], lsmb + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mbv[i/4], ma[i%4], mc[i]);\n\
            lsma += 8 * 64;\n\
            lsmb += 4 * 64;\n\
        }\n\
    }\n\
    device float *C = out + (ulong)(r0 + 32u * (sgitg & 1u))\n\
                    + (ulong)(r1 + 16u * (sgitg >> 1)) * (ulong)d_out;\n\
    for (short i = 0; i < 8; i++)\n\
        simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)d_out * (i / 4), d_out, 0, false);\n\
}\n";

/// 64-ROW twin of [`F16MM_TMPL`]. THIS IS A MECHANISM TEST, not an assumed win.
///
/// mm64 (Q4_K) gained 1.10-1.13x, attributed to DEQUANT amortization: 128 FLOP per dequant
/// instead of 64. This kernel has NO dequant. So if that attribution is right, the 64-row
/// f16 twin should gain ~NOTHING. If it gains anyway, the real mechanism is the shared
/// WEIGHT-TILE STAGING (which 64 rows also halves) and the Q4_K explanation is wrong.
/// Either outcome is worth having: a win is free throughput on ffn_down/attn_v, a null
/// result confirms the mechanism claimed for mm64.
const F16MM64_TMPL: &str = "#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_f16_mm{SUFFIX}(\n\
        device const half  *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint3  tgpig [[threadgroup_position_in_grid]],\n\
        ushort tiitg [[thread_index_in_threadgroup]],\n\
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    threadgroup half sa[2048];\n\
    threadgroup half sb[2048];\n\
    const uint r0 = tgpig.y * 64u;\n\
    const uint r1 = tgpig.x * 64u;\n\
    const ushort lr0 = tiitg / 2u;\n\
    const ushort il0 = tiitg % 2u;\n\
    const ushort lr1 = tiitg / 4u;\n\
    const ushort iy  = 8u * (tiitg % 4u);\n\
    simdgroup_float8x8 mc[16];\n\
    for (short i = 0; i < 16; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);\n\
    for (uint loop_k = 0u; loop_k < d_in; loop_k += 32u) {\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        {\n\
            /* Weights are already f16: stage 16 consecutive K values straight into the
               8x8-interleaved tile. This is the whole point — the Q6_K decode that used to
               run here, once per output tile, now runs once per tensor at load time. */\n\
            device const half *arow = w + (ulong)(r0 + lr0) * (ulong)d_in + loop_k + 16u * il0;\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                const half v = arow[i];\n\
                const ushort sx = 2u * il0 + i / 8u;\n\
                const ushort ly = i % 8u;\n\
                const ushort ib = 8u * sx + sy;\n\
                sa[64u * ib + 8u * ly + lx] = v;\n\
            }\n\
        }\n\
        /* 64 activation rows over 128 threads = TWO passes; the row-fragment index spans
           0..7, so the block stride is 8*sx+sy rather than 4*sx+sy. */\n\
        for (ushort pass = 0; pass < 2u; pass++) {\n\
            const ushort row = lr1 + 32u * pass;\n\
            const ushort sx = tiitg % 4u;\n\
            const ushort sy = row / 8u;\n\
            const ushort ly = row % 8u;\n\
            const ushort ib = 8u * sx + sy;\n\
            device const float *yp = x + (ulong)(r1 + row) * (ulong)d_in + loop_k + iy;\n\
            for (ushort i = 0; i < 8u; i++) sb[64u * ib + 8u * ly + i] = (half)yp[i];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        threadgroup const half *lsma = sa + 4u * 64u * (sgitg % 2u);\n\
        threadgroup const half *lsmb = sb + 4u * 64u * (sgitg / 2u);\n\
        for (short ik = 0; ik < 4; ik++) {\n\
            simdgroup_half8x8 ma[4], mbv[4];\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(mbv[i], lsmb + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 16; i++) simdgroup_multiply_accumulate(mc[i], mbv[i/4], ma[i%4], mc[i]);\n\
            lsma += 8 * 64;\n\
            lsmb += 8 * 64;\n\
        }\n\
    }\n\
    device float *C = out + (ulong)(r0 + 32u * (sgitg & 1u))\n\
                    + (ulong)(r1 + 32u * (sgitg >> 1)) * (ulong)d_out;\n\
    for (short i = 0; i < 16; i++)\n\
        simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)d_out * (i / 4), d_out, 0, false);\n\
}\n";

/// Attention kernel (QB=64 mmaw), templated on the K-RING ELEMENT TYPE.
///
/// K is staged into threadgroup memory as `half` either way, so an f16 K ring discards
/// NOTHING the kernel was not already discarding => the f16 variant must be BIT-IDENTICAL.
/// It halves K read bytes and removes a float4->half4 CONVERT per 4 elements, which matters
/// because staging is ~16% of attention bandwidth but ~57% of its instruction mix.
///
/// ⚠ V is NOT templated here: it is loaded as `simdgroup_float8x8` straight from the f32
/// ring and PV runs in f32, so an f16 V ring would CHANGE NUMERICS. Separate change.
/// The real PV fragment block: f32 P from ssh, f32 V straight from the ring.
const PV_REAL: &str = "simdgroup_float8x8 pf, vf;\n\
                simdgroup_load(pf, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
                const ulong vbase = (ulong)(t0 + kf * 8u) * kv_row + (ulong)kvh * dh + dc * 8u;\n\
                simdgroup_load(vf, vc + vbase, kv_row, 0, false);";

const SOFTMAX_REAL: &str = "        bool rsk = false;\n\
        {\n\
            const uint r    = e >> 2;          /* query row 0..7   */\n\
            const uint part = e & 3u;          /* key quarter 0..3 */\n\
            const uint c0   = part * (KB / 4u);\n\
            const uint gq   = q0 + r;\n\
            const uint seq  = pos + gq + 1u;\n\
            threadgroup float *srow = ssh + sg * 8u * KB + r * KB;\n\
            const float m_old = mst[sg * 8u + r];\n\
            float mpart = m_old;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const bool ok = (gq < kq) && (c < nt) && (t0 + c < seq);\n\
                const float v = ok ? srow[c] * scale : -INFINITY;\n\
                srow[c] = v;\n\
                mpart = max(mpart, v);\n\
            }\n\
            /* reduce max across the 4 lanes owning this row (lanes r*4 .. r*4+3) */\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 1u));\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 2u));\n\
            const float m_new = mpart;\n\
            float lpart = 0.0f;\n\
            threadgroup float *prow = ssh + sg * 8u * KB + r * KB;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const float sv = srow[c];\n\
                const float pv = (sv == -INFINITY) ? 0.0f : {PEXPR};\n\
                prow[c] = pv;\n\
                lpart += pv;\n\
            }\n\
            lpart += simd_shuffle_xor(lpart, 1u);\n\
            lpart += simd_shuffle_xor(lpart, 2u);\n\
            const float corr = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);\n\
            /* every lane of a row computes the same corr, so this is an AND over the 8 rows */\n\
            rsk = simd_all(corr == 1.0f);\n\
            if (part == 0u) {\n\
                mst[sg * 8u + r] = m_new;\n\
                lst[sg * 8u + r] = lst[sg * 8u + r] * corr + lpart;\n\
                for (uint c = 0u; c < 8u; c++)\n\
                    dsh[sg * 64u + r * 8u + c] = (half)((c == r) ? corr : 0.0f);\n\
            }\n\
        }\n";

const ATTN_MMAW_TMPL: &str = "#include <metal_stdlib>\n\
using namespace metal;\n\
#define QB 64u\n\
#define KB 24u\n\
kernel void ds4_kernel_qwen_attn_verify_mmaw{SUFFIX}(\n\
        device const float *q      [[buffer(0)]],\n\
        device const {KTYPE} *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qblk = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint q0   = qblk * QB + sg * 8u;   /* first query of this simdgroup */\n\
    const uint ndh  = dh / 8u;               /* head-dim fragments */\n\
    threadgroup half  qsh[QB * 128];\n\
    threadgroup half  ksh[KB * 128];\n\
    threadgroup float ssh[8 * 8 * KB];       /* S / P scratch, per simdgroup */\n\

    threadgroup float mst[8 * 8];            /* running max per query */\n\
    threadgroup float lst[8 * 8];            /* running sum per query */\n\
    threadgroup half  dsh[8 * 64];           /* per-simdgroup diagonal matrix */\n\
    /* Stage Q for the whole threadgroup once. */\n\
    for (uint idx = tpitg; idx < QB * dh; idx += 256u) {\n\
        const uint qq = idx / dh;\n\
        const uint dd = idx % dh;\n\
        const uint gq = qblk * QB + qq;\n\
        qsh[qq * dh + dd] = (gq < kq) ? (half)q[(ulong)(gq * nh + head) * dh + dd] : (half)0;\n\
    }\n\
    if (e < 8u) { mst[sg * 8u + e] = -INFINITY; lst[sg * 8u + e] = 0.0f; }\n\
    simdgroup_float8x8 acc_o[16];\n\
    for (uint i = 0u; i < ndh; i++) acc_o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    const uint qlast   = min(qblk * QB + QB - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += KB) {\n\
        const uint nt = min(KB, seq_max - t0);\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* VECTORIZED staging: one float4 load + one half4 store per 4 elements instead of\n\
           four scalar load/convert/store triples. Same addresses, same coalescing (adjacent\n\
           threads still take adjacent 16-byte chunks) — only the instruction count changes.\n\
           K/V staging is ~16% of attention BANDWIDTH but ~192 scalar ops per thread per key\n\
           block against ~144 matrix instructions, so it may be INSTRUCTION-bound. */\n\
        for (uint i4 = tpitg; i4 < (KB * dh) / 4u; i4 += 256u) {\n\
            const uint e0 = i4 * 4u;\n\
            const uint tl = e0 / dh;\n\
            const uint dd = e0 % dh;\n\
            threadgroup half *kdst = ksh + tl * dh + dd;\n\
            if (tl < nt) {\n\
                const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh + dd;\n\
                {KLOAD}\n\
            } else {\n\
                *((threadgroup half4 *)kdst) = half4(0.0h);\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* S = Q * K^T : 4 key-fragments of 8, accumulated over head-dim fragments. */\n\
        for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            for (uint dc = 0u; dc < {DCQK}; dc++) {\n\
                simdgroup_half8x8 qf, kf8;\n\
                simdgroup_load(qf, qsh + (sg * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_load(kf8, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, {KTRANS});\n\
                simdgroup_multiply_accumulate(acc_s, qf, kf8, acc_s);\n\
            }\n\
            simdgroup_store(acc_s, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* Online softmax over this key block, across ALL 32 lanes: 4 lanes per query row,\n\
           8 keys each, combined with simd shuffles. The first version ran this on 8 lanes\n\
           (one per row) with 24 idle while each walked all 32 keys serially — the matrix ops\n\
           around it are fast, so that scalar phase was the limiter. */\n\
        /* corr == 1 for every row in this simdgroup means diag(corr) is the identity and\n\
           the O rescale below is a no-op. Detected with a simdgroup-wide AND. */\n\
        {SOFTMAX}\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* O = diag(corr) * O  — per-row rescale as ONE matrix multiply per fragment. */\n\
        {RESCALE}\n\
        /* O += P * V */\n\
        {PVUNROLL}\n\
        for (uint dc = 0u; dc < {DCPV}; dc++) {\n\
            for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
                /* FLOAT fragments: P is already float, V comes STRAIGHT FROM THE f32 RING\n\
                   (stride kv_row) — no vsh, no half conversion, 8 KB of threadgroup memory\n\
                   freed for a larger key block. */\n\
                {PVBLOCK}\n\
                simdgroup_multiply_accumulate(acc_o[dc], pf, vf, acc_o[dc]);\n\
            }\n\
        }\n\
    }\n\
    /* Normalize by the running sum, again as a diagonal multiply. */\n\
    if (e < 8u) {\n\
        const float l = lst[sg * 8u + e];\n\
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
        for (uint c = 0u; c < 8u; c++) dsh[sg * 64u + e * 8u + c] = (half)((c == e) ? inv : 0.0f);\n\
    }\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 dinv;\n\
    simdgroup_load(dinv, dsh + sg * 64u, 8, 0, false);\n\
    for (uint dc = 0u; dc < ndh; dc++) {\n\
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
        simdgroup_multiply_accumulate(tmp, dinv, acc_o[dc], tmp);\n\
        if (q0 < kq)\n\
            simdgroup_store(tmp, out + (ulong)(q0 * nh + head) * dh + dc * 8u, (ulong)nh * dh, 0, false);\n\
    }\n\
}\n";

impl MetalState {
    // ───────────────────────── matvec (f32) ─────────────────────────────
    //
    // GLM Phase 2 uses SELF-CONTAINED inline-MSL kernels (compiled into their
    // own libraries, like the interleaved-RoPE / sigmoid kernels) rather than
    // the generic `matvec_f32_impl`/`rms_norm_impl`, because those depend on the
    // antirez bridge MSL (`upstream/ds4/metal/*.metal`), which is not present in
    // an isolated worktree (the bridge is preamble-only → the kernels never
    // load). A plain f32 matvec/rms-norm has no quantization or tensor-core
    // tricks, so a simple portable kernel is bit-faithful to the CPU oracle and
    // removes the infra dependency. The production DS4-V4 path keeps using the
    // bridge kernels; this is the GLM kernel-parity surface.

    /// Build (or fetch cached) a plain f32 matvec pipeline:
    /// `out[n] = sum_k w[n*d_in+k] * x[k]` (weight row-major `[d_out, d_in]`).
    /// One threadgroup per output row, simd-reduced over `d_in`.
    pub(crate) fn ensure_glm_matvec_f32_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_f32_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_f32(\n\
        device const float *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    device const float *wr = w + (ulong)row * d_in;\n\
    float acc = 0.0f;\n\
    for (uint k = lid; k < d_in; k += tcnt) acc += wr[k] * x[k];\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_f32 library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_f32", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_f32 function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_f32 pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_f32_pipeline.set(pso);
        Ok(self.glm_matvec_f32_pipeline.get().unwrap())
    }

    /// Plain f32 matvec on Metal. `w.len() == d_out * d_in`, `x.len() == d_in`.
    /// Matches `glm5_ref::linear` for a single row.
    pub(crate) fn glm_matvec_f32_impl(
        &self,
        w: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(
            w.len() == d_out * d_in,
            "glm_matvec_f32: w.len ({}) != d_out*d_in ({d_out}*{d_in})",
            w.len()
        );
        anyhow::ensure!(d_out > 0 && d_in > 0, "glm_matvec_f32: empty dims");
        let pipeline = self.ensure_glm_matvec_f32_pipeline()?.to_owned();
        let w_buf = new_input_buffer(&self.device, w);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);

        // threads per group: a pow2 <= 256 that covers d_in reasonably.
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < d_in as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_f32_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    /// `glm_matvec_f32` reading the weight from the name-keyed f32 cache (constant
    /// router/indexer projections → dequant + upload once).
    pub(crate) fn glm_matvec_f32_cached_impl(
        &self,
        name: &str,
        dequant: impl FnOnce() -> Result<Vec<f32>>,
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(d_out > 0 && d_in > 0, "glm_matvec_f32_cached: empty dims");
        let pipeline = self.ensure_glm_matvec_f32_pipeline()?.to_owned();
        let w_buf = self.cached_f32_buf(name, dequant)?;
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < d_in as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_f32_cached_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    /// `glm_matvec_f32` for a hot MoE expert, reading the weight from the bounded
    /// expert LRU (keyed by `key`=`name#e`). A hit skips the dequant + upload; a
    /// miss dequants, uploads, and inserts (evicting LRU experts over the cap).
    pub(crate) fn glm_matvec_f32_expert_cached_impl(
        &self,
        key: &str,
        dequant: impl FnOnce() -> Result<Vec<f32>>,
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(
            d_out > 0 && d_in > 0,
            "glm_matvec_f32_expert_cached: empty dims"
        );
        let pipeline = self.ensure_glm_matvec_f32_pipeline()?.to_owned();
        let w_buf = self.cached_expert_f32_buf(key, dequant)?;
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < d_in as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_f32_expert_cached_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    // ───────────────── matvec IQ1_S (GPU inline dequant) ─────────────────
    //
    // out[row] = Σ_k W[row,k]·x[k], where W[row] is IQ1_S quantized (50 B / 256
    // weights): f16 super-scale d, then 8 sub-blocks each with a 3-bit scale, a
    // sign bit, and four 11-bit grid indices → 8 packed int8 grid values. Reads
    // the 50 B blocks + grid DIRECTLY (no f32 weight materialized or uploaded) —
    // the weight-prep lever. Math is line-for-line `glm5_stream::dequant_iq1_s`.

    pub(crate) fn ensure_glm_matvec_iq1_s_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq1_s_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq1_s(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        device const ulong *grid  [[buffer(3)]],\n\
        constant uint      &d_in  [[buffer(4)]],\n\
        constant uint      &d_out [[buffer(5)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    const float DELTA = 0.125f;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 50ul;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 50ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        device const uchar *qs = blk + 2;\n\
        device const uchar *qhp = blk + 34;\n\
        uint kbase = b * 256u;\n\
        for (uint ib = 0u; ib < 8u; ib++) {\n\
            ushort qh = (ushort)qhp[2u*ib] | ((ushort)qhp[2u*ib+1u] << 8);\n\
            float dl = d * (float)(2u*((qh >> 12) & 7u) + 1u);\n\
            float delta = (qh & 0x8000u) ? -DELTA : DELTA;\n\
            for (uint l = 0u; l < 4u; l++) {\n\
                uint gi = (uint)qs[4u*ib + l] | ((((uint)qh >> (3u*l)) & 7u) << 8);\n\
                ulong g = grid[gi];\n\
                uint k = kbase + ib*32u + l*8u;\n\
                for (uint j = 0u; j < 8u; j++) {\n\
                    int gv = (int)(char)((g >> (8u*j)) & 0xffu);\n\
                    acc += dl * ((float)gv + delta) * x[k + j];\n\
                }\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq1_s library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq1_s", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq1_s function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq1_s pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq1_s_pipeline.set(pso);
        Ok(self.glm_matvec_iq1_s_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_iq1s_grid_buf(&self) -> metal::Buffer {
        if let Some(b) = self.glm_iq1s_grid_buf.get() {
            return b.to_owned();
        }
        let grid = ds4_engine::glm5_stream::iq1s_grid();
        let buf = new_input_buffer(&self.device, &grid[..]);
        let _ = self.glm_iq1s_grid_buf.set(buf);
        self.glm_iq1s_grid_buf.get().unwrap().to_owned()
    }

    /// `out[row] = Σ_k W[row,k]·x[k]` with W in IQ1_S (50 B / 256 weights),
    /// dequantized inline on the GPU. `w_bytes` = `d_out × (d_in/256) × 50` bytes.
    pub(crate) fn glm_matvec_iq1_s_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(
            d_in % 256 == 0,
            "glm_matvec_iq1_s: d_in {d_in} not a multiple of 256"
        );
        anyhow::ensure!(d_out > 0 && d_in > 0, "glm_matvec_iq1_s: empty dims");
        let n_blk = d_in / 256;
        let expect = d_out * n_blk * 50;
        anyhow::ensure!(
            w_bytes.len() == expect,
            "glm_matvec_iq1_s: w_bytes {} != d_out*n_blk*50 ({d_out}*{n_blk}*50={expect})",
            w_bytes.len()
        );
        let pipeline = self.ensure_glm_matvec_iq1_s_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq1s_grid_buf();
        // Cache + no-copy the (constant) quantized weight bytes by (ptr,len): each
        // IQ1_S weight is wrapped from the mmap ONCE and reused every token — kills
        // the per-token re-copy/re-fault that became host-glue after wiring.
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &grid_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(4, 4, &di as *const _ as *const _);
        enc.set_bytes(5, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_iq1_s_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    // ───────── matvec IQ3_XXS / IQ2_XXS (GPU inline dequant) ─────────
    //
    // The MoE-expert lever: ffn_down experts are ~all IQ3_XXS (98 B / 256 w),
    // ffn_gate/up upcasts are IQ2_XXS (66 B / 256 w) — together ~98% of the
    // f32-fallback expert uploads. Both read the i-quant blocks + grid + ksigns
    // ON-DEVICE (no f32 materialized / uploaded). Math is line-for-line
    // `glm5_stream::{dequant_iq3_xxs, dequant_iq2_xxs}`; output element p within
    // each 8-lane group uses sign bit p (kmask[p]=1<<p).

    pub(crate) fn ensure_glm_iq_ksigns_buf(&self) -> metal::Buffer {
        if let Some(b) = self.glm_iq_ksigns_buf.get() {
            return b.to_owned();
        }
        let ks = ds4_engine::glm5_stream::iq_ksigns();
        let buf = new_input_buffer(&self.device, &ks[..]);
        let _ = self.glm_iq_ksigns_buf.set(buf);
        self.glm_iq_ksigns_buf.get().unwrap().to_owned()
    }

    pub(crate) fn ensure_glm_iq3xxs_grid_buf(&self) -> metal::Buffer {
        if let Some(b) = self.glm_iq3xxs_grid_buf.get() {
            return b.to_owned();
        }
        let grid = ds4_engine::glm5_stream::iq3xxs_grid();
        let buf = new_input_buffer(&self.device, &grid[..]);
        let _ = self.glm_iq3xxs_grid_buf.set(buf);
        self.glm_iq3xxs_grid_buf.get().unwrap().to_owned()
    }

    pub(crate) fn ensure_glm_iq2xxs_grid_buf(&self) -> metal::Buffer {
        if let Some(b) = self.glm_iq2xxs_grid_buf.get() {
            return b.to_owned();
        }
        let grid = ds4_engine::glm5_stream::iq2xxs_grid();
        let buf = new_input_buffer(&self.device, &grid[..]);
        let _ = self.glm_iq2xxs_grid_buf.set(buf);
        self.glm_iq2xxs_grid_buf.get().unwrap().to_owned()
    }

    pub(crate) fn ensure_glm_matvec_iq3_xxs_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq3_xxs_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq3_xxs(\n\
        device const uchar *w      [[buffer(0)]],\n\
        device const float *x      [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        device const uint  *grid   [[buffer(3)]],\n\
        device const uchar *ksigns [[buffer(4)]],\n\
        constant uint      &d_in   [[buffer(5)]],\n\
        constant uint      &d_out  [[buffer(6)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 98ul;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 98ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        device const uchar *qs  = blk + 2;\n\
        device const uchar *sas = blk + 66;\n\
        uint kbase = b * 256u;\n\
        for (uint ib32 = 0u; ib32 < 8u; ib32++) {\n\
            device const uchar *sp = sas + 4u*ib32;\n\
            uint aux32 = (uint)sp[0] | ((uint)sp[1]<<8) | ((uint)sp[2]<<16) | ((uint)sp[3]<<24);\n\
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;\n\
            for (uint l = 0u; l < 4u; l++) {\n\
                uchar signs = ksigns[(aux32 >> (7u*l)) & 127u];\n\
                uint g1 = grid[qs[8u*ib32 + 2u*l]];\n\
                uint g2 = grid[qs[8u*ib32 + 2u*l + 1u]];\n\
                uint k = kbase + ib32*32u + l*8u;\n\
                for (uint j = 0u; j < 4u; j++) {\n\
                    int gv = (int)(char)((g1 >> (8u*j)) & 0xffu);\n\
                    float s = ((signs >> j) & 1u) ? -1.0f : 1.0f;\n\
                    acc += db * (float)gv * s * x[k + j];\n\
                }\n\
                for (uint j = 0u; j < 4u; j++) {\n\
                    int gv = (int)(char)((g2 >> (8u*j)) & 0xffu);\n\
                    float s = ((signs >> (j+4u)) & 1u) ? -1.0f : 1.0f;\n\
                    acc += db * (float)gv * s * x[k + 4u + j];\n\
                }\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq3_xxs compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq3_xxs", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq3_xxs lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq3_xxs pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq3_xxs_pipeline.set(pso);
        Ok(self.glm_matvec_iq3_xxs_pipeline.get().unwrap())
    }

    /// IQ4_XS inline-dequant matvec. Unlike the iq1/2/3 kernels (block-strided),
    /// this is ELEMENT-strided (thread lid → k=lid,lid+tcnt,…) with the SAME
    /// threadgroup tree reduction as `ds4_kernel_glm_matvec_f32`, and dequants each
    /// element exactly as `dequant_iq4_xs` (d·(ls-32)·kvalues_iq4nl[nibble]) → the
    /// per-op f32-dequant path it replaces is BIT-IDENTICAL (same values, same
    /// accumulation order). block_iq4_xs = 136 B / 256 w: d(half,0..2) scales_h
    /// u16(2..4) scales_l[4](4..8) qs[128](8..136).
    pub(crate) fn ensure_glm_matvec_iq4_xs_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq4_xs_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq4_xs(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    const int kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 136ul;\n\
    float acc = 0.0f;\n\
    for (uint k = lid; k < d_in; k += tcnt) {\n\
        uint bi = k >> 8;\n\
        uint kin = k & 255u;\n\
        device const uchar *blk = wr + (ulong)bi * 136ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        ushort sh = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
        device const uchar *sl = blk + 4;\n\
        device const uchar *qs = blk + 8;\n\
        uint ib = kin >> 5;\n\
        uint within = kin & 31u;\n\
        int ls = (int)((sl[ib >> 1] >> (4u*(ib & 1u))) & 0xfu) | ((int)((sh >> (2u*ib)) & 3u) << 4);\n\
        float dl = d * (float)(ls - 32);\n\
        uchar qb = qs[ib*16u + (within & 15u)];\n\
        uint nib = (within < 16u) ? (uint)(qb & 0xfu) : (uint)(qb >> 4);\n\
        float wv = dl * (float)kv[nib];\n\
        acc += wv * x[k];\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        // fast-math OFF: forbid the compiler from reassociating dl·kv·x (it was
        // contracting kv·x instead of dl·kv → ~512 ULP drift vs the f32 path, which
        // rounds dl·kv first). With contraction off, wv=dl·kv rounds before ·x,
        // matching dequant_iq4_xs + glm_matvec_f32 bit-for-bit.
        let options = metal::CompileOptions::new();
        options.set_fast_math_enabled(false);
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq4_xs compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq4_xs", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq4_xs lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq4_xs pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq4_xs_pipeline.set(pso);
        Ok(self.glm_matvec_iq4_xs_pipeline.get().unwrap())
    }

    pub(crate) fn glm_matvec_iq4_xs_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(
            d_in % 256 == 0,
            "glm_matvec_iq4_xs: d_in {d_in} not a multiple of 256"
        );
        anyhow::ensure!(d_out > 0 && d_in > 0, "glm_matvec_iq4_xs: empty dims");
        let n_blk = d_in / 256;
        let expect = d_out * n_blk * 136;
        anyhow::ensure!(
            w_bytes.len() == expect,
            "glm_matvec_iq4_xs: w_bytes {} != d_out*n_blk*136 ({expect})",
            w_bytes.len()
        );
        let pipeline = self.ensure_glm_matvec_iq4_xs_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < d_in as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_iq4_xs_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    pub(crate) fn ensure_glm_matvec_iq2_xxs_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq2_xxs_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq2_xxs(\n\
        device const uchar *w      [[buffer(0)]],\n\
        device const float *x      [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        device const ulong *grid   [[buffer(3)]],\n\
        device const uchar *ksigns [[buffer(4)]],\n\
        constant uint      &d_in   [[buffer(5)]],\n\
        constant uint      &d_out  [[buffer(6)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 66ul;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 66ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        device const uchar *qs = blk + 2;\n\
        uint kbase = b * 256u;\n\
        for (uint ib32 = 0u; ib32 < 8u; ib32++) {\n\
            device const uchar *p = qs + ib32*8u;\n\
            uint aux_g = (uint)p[0] | ((uint)p[1]<<8) | ((uint)p[2]<<16) | ((uint)p[3]<<24);\n\
            uint aux_s = (uint)p[4] | ((uint)p[5]<<8) | ((uint)p[6]<<16) | ((uint)p[7]<<24);\n\
            float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;\n\
            for (uint kk = 0u; kk < 4u; kk++) {\n\
                uint idx = (aux_g >> (8u*kk)) & 0xffu;\n\
                ulong gb = grid[idx];\n\
                uchar signs = ksigns[(aux_s >> (7u*kk)) & 127u];\n\
                uint k = kbase + ib32*32u + kk*8u;\n\
                for (uint i = 0u; i < 8u; i++) {\n\
                    int gv = (int)(char)((gb >> (8u*i)) & 0xffu);\n\
                    float s = ((signs >> i) & 1u) ? -1.0f : 1.0f;\n\
                    acc += dl * (float)gv * s * x[k + i];\n\
                }\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq2_xxs compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq2_xxs", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq2_xxs lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq2_xxs pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq2_xxs_pipeline.set(pso);
        Ok(self.glm_matvec_iq2_xxs_pipeline.get().unwrap())
    }

    /// `out[row] = Σ_k W[row,k]·x[k]` with W in IQ3_XXS (98 B / 256 w), dequantized
    /// inline on the GPU. `w_bytes` = `d_out × (d_in/256) × 98`.
    pub(crate) fn glm_matvec_iq3_xxs_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        self.glm_matvec_iq_xxs(w_bytes, x, d_out, 98, false)
    }

    /// IQ2_XXS (66 B / 256 w) inline-dequant matvec.
    pub(crate) fn glm_matvec_iq2_xxs_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        self.glm_matvec_iq_xxs(w_bytes, x, d_out, 66, true)
    }

    /// Shared dispatch for the two XXS i-quant matvecs (`blk_bytes` = 98 IQ3 / 66
    /// IQ2; `is_iq2` picks the pipeline + grid). One threadgroup per output row,
    /// reducing over the `d_in/256` blocks — same shape as the IQ1_S kernel.
    fn glm_matvec_iq_xxs(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
        blk_bytes: usize,
        is_iq2: bool,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(
            d_in % 256 == 0,
            "glm_matvec_iq_xxs: d_in {d_in} not a multiple of 256"
        );
        anyhow::ensure!(d_out > 0 && d_in > 0, "glm_matvec_iq_xxs: empty dims");
        let n_blk = d_in / 256;
        let expect = d_out * n_blk * blk_bytes;
        anyhow::ensure!(
            w_bytes.len() == expect,
            "glm_matvec_iq_xxs: w_bytes {} != d_out*n_blk*{blk_bytes} ({d_out}*{n_blk}*{blk_bytes}={expect})",
            w_bytes.len()
        );
        let (pipeline, grid_buf) = if is_iq2 {
            (
                self.ensure_glm_matvec_iq2_xxs_pipeline()?.to_owned(),
                self.ensure_glm_iq2xxs_grid_buf(),
            )
        } else {
            (
                self.ensure_glm_matvec_iq3_xxs_pipeline()?.to_owned(),
                self.ensure_glm_iq3xxs_grid_buf(),
            )
        };
        let ksigns_buf = self.ensure_glm_iq_ksigns_buf();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &grid_buf, 0);
        crate::macos::cc_sb(enc, 4, &ksigns_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(5, 4, &di as *const _ as *const _);
        enc.set_bytes(6, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(
            cmd_buf,
            if is_iq2 {
                "glm_matvec_iq2_xxs_impl"
            } else {
                "glm_matvec_iq3_xxs_impl"
            },
        );
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    // ───── batched i-quant matmul twins (MoE-across-tokens lever) ─────
    //
    // Same 2D→1D flattened-grid batching as the K-quant twins, plus the codebook
    // `grid` (+ `ksigns` for XXS) buffers. Each (out,row) replicates the matvec's
    // block-strided + tree reduction EXACTLY → bit-identical.

    /// Compile a batched i-quant matmul kernel around `body` (the per-block dequant,
    /// lifted from the matvec inner loop with `x`→`xr`). `has_ksigns` adds buffer 4
    /// and shifts d_in/d_out/rows to 5/6/7 (else 4/5/6).
    fn compile_glm_matmul_iq(
        &self,
        name: &str,
        blk_bytes: usize,
        grid_ty: &str,
        has_ksigns: bool,
        body: &str,
    ) -> Result<metal::ComputePipelineState> {
        let base = if has_ksigns { 5 } else { 4 };
        let mut src = String::new();
        src += "#include <metal_stdlib>\nusing namespace metal;\n";
        src += "kernel void ";
        src += name;
        src += "(\n";
        src += "device const uchar *w [[buffer(0)]],\n";
        src += "device const float *x [[buffer(1)]],\n";
        src += "device float *out [[buffer(2)]],\n";
        src += &format!("device const {grid_ty} *grid [[buffer(3)]],\n");
        if has_ksigns {
            src += "device const uchar *ksigns [[buffer(4)]],\n";
        }
        src += &format!("constant uint &d_in [[buffer({base})]],\n");
        src += &format!("constant uint &d_out [[buffer({})]],\n", base + 1);
        src += &format!("constant uint &rows [[buffer({})]],\n", base + 2);
        src += "uint gid [[threadgroup_position_in_grid]],\n";
        src += "uint lid [[thread_position_in_threadgroup]],\n";
        src += "uint tcnt [[threads_per_threadgroup]]) {\n";
        src += "if (gid >= rows * d_out) return;\n";
        src += "uint orow = gid % d_out;\n uint brow = gid / d_out;\n";
        src += "uint n_blk = d_in / 256u;\n";
        src +=
            &format!("device const uchar *wr = w + (ulong)orow * (ulong)n_blk * {blk_bytes}ul;\n");
        src += "device const float *xr = x + (ulong)brow * (ulong)d_in;\n";
        src += "float acc = 0.0f;\n";
        src += "for (uint b = lid; b < n_blk; b += tcnt) {\n";
        src += &format!("device const uchar *blk = wr + (ulong)b * {blk_bytes}ul;\n");
        src += "uint kbase = b * 256u;\n";
        src += body;
        src += "\n}\n";
        src += "threadgroup float scratch[256];\n scratch[lid] = acc;\n";
        src += "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        src += "for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n";
        src += "if (lid < s) scratch[lid] += scratch[lid + s];\n";
        src += "threadgroup_barrier(mem_flags::mem_threadgroup);\n}\n";
        src += "if (lid == 0u) out[(ulong)brow * d_out + orow] = scratch[0];\n}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("{name} compile failed: {}", e))?;
        let func = lib
            .get_function(name, None)
            .map_err(|e| anyhow::anyhow!("{name} lookup: {}", e))?;
        self.device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("{name} pipeline: {}", e))
    }

    pub(crate) fn ensure_glm_matmul_iq1_s_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_iq1_s_pipeline.get() {
            return Ok(p);
        }
        let body = "\
ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
float d = (float)as_type<half>(hb);\n\
device const uchar *qs = blk + 2;\n\
device const uchar *qhp = blk + 34;\n\
for (uint ib = 0u; ib < 8u; ib++) {\n\
    ushort qh = (ushort)qhp[2u*ib] | ((ushort)qhp[2u*ib+1u] << 8);\n\
    float dl = d * (float)(2u*((qh >> 12) & 7u) + 1u);\n\
    float delta = (qh & 0x8000u) ? -0.125f : 0.125f;\n\
    for (uint l = 0u; l < 4u; l++) {\n\
        uint gi = (uint)qs[4u*ib + l] | ((((uint)qh >> (3u*l)) & 7u) << 8);\n\
        ulong g = grid[gi];\n\
        uint k = kbase + ib*32u + l*8u;\n\
        for (uint j = 0u; j < 8u; j++) {\n\
            int gv = (int)(char)((g >> (8u*j)) & 0xffu);\n\
            acc += dl * ((float)gv + delta) * xr[k + j];\n\
        }\n\
    }\n\
}";
        let pso =
            self.compile_glm_matmul_iq("ds4_kernel_glm_matmul_iq1_s", 50, "ulong", false, body)?;
        let _ = self.glm_matmul_iq1_s_pipeline.set(pso);
        Ok(self.glm_matmul_iq1_s_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matmul_iq3_xxs_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_iq3_xxs_pipeline.get() {
            return Ok(p);
        }
        let body = "\
ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
float d = (float)as_type<half>(hb);\n\
device const uchar *qs  = blk + 2;\n\
device const uchar *sas = blk + 66;\n\
for (uint ib32 = 0u; ib32 < 8u; ib32++) {\n\
    device const uchar *sp = sas + 4u*ib32;\n\
    uint aux32 = (uint)sp[0] | ((uint)sp[1]<<8) | ((uint)sp[2]<<16) | ((uint)sp[3]<<24);\n\
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;\n\
    for (uint l = 0u; l < 4u; l++) {\n\
        uchar signs = ksigns[(aux32 >> (7u*l)) & 127u];\n\
        uint g1 = grid[qs[8u*ib32 + 2u*l]];\n\
        uint g2 = grid[qs[8u*ib32 + 2u*l + 1u]];\n\
        uint k = kbase + ib32*32u + l*8u;\n\
        for (uint j = 0u; j < 4u; j++) { int gv = (int)(char)((g1 >> (8u*j)) & 0xffu); float s = ((signs >> j) & 1u) ? -1.0f : 1.0f; acc += db * (float)gv * s * xr[k + j]; }\n\
        for (uint j = 0u; j < 4u; j++) { int gv = (int)(char)((g2 >> (8u*j)) & 0xffu); float s = ((signs >> (j+4u)) & 1u) ? -1.0f : 1.0f; acc += db * (float)gv * s * xr[k + 4u + j]; }\n\
    }\n\
}";
        let pso =
            self.compile_glm_matmul_iq("ds4_kernel_glm_matmul_iq3_xxs", 98, "uint", true, body)?;
        let _ = self.glm_matmul_iq3_xxs_pipeline.set(pso);
        Ok(self.glm_matmul_iq3_xxs_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matmul_iq2_xxs_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_iq2_xxs_pipeline.get() {
            return Ok(p);
        }
        let body = "\
ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
float d = (float)as_type<half>(hb);\n\
device const uchar *qs = blk + 2;\n\
for (uint ib32 = 0u; ib32 < 8u; ib32++) {\n\
    device const uchar *p = qs + ib32*8u;\n\
    uint aux_g = (uint)p[0] | ((uint)p[1]<<8) | ((uint)p[2]<<16) | ((uint)p[3]<<24);\n\
    uint aux_s = (uint)p[4] | ((uint)p[5]<<8) | ((uint)p[6]<<16) | ((uint)p[7]<<24);\n\
    float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;\n\
    for (uint kk = 0u; kk < 4u; kk++) {\n\
        uint idx = (aux_g >> (8u*kk)) & 0xffu;\n\
        ulong gb = grid[idx];\n\
        uchar signs = ksigns[(aux_s >> (7u*kk)) & 127u];\n\
        uint k = kbase + ib32*32u + kk*8u;\n\
        for (uint i = 0u; i < 8u; i++) { int gv = (int)(char)((gb >> (8u*i)) & 0xffu); float s = ((signs >> i) & 1u) ? -1.0f : 1.0f; acc += dl * (float)gv * s * xr[k + i]; }\n\
    }\n\
}";
        let pso =
            self.compile_glm_matmul_iq("ds4_kernel_glm_matmul_iq2_xxs", 66, "ulong", true, body)?;
        let _ = self.glm_matmul_iq2_xxs_pipeline.set(pso);
        Ok(self.glm_matmul_iq2_xxs_pipeline.get().unwrap())
    }

    /// Batched IQ1_S matmul `[rows×d_in]`@Wᵀ→`[rows×d_out]`; bit-identical to per-row glm_matvec_iq1_s.
    pub(crate) fn glm_matmul_iq1_s_impl(
        &self,
        w: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self.ensure_glm_matmul_iq1_s_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq1s_grid_buf();
        self.glm_matmul_iq_dispatch(
            &pipeline,
            w,
            x,
            rows,
            d_in,
            d_out,
            50,
            &grid_buf,
            None,
            4,
            "glm_matmul_iq1_s_impl",
        )
    }
    /// Batched IQ3_XXS matmul; bit-identical to per-row glm_matvec_iq3_xxs.
    pub(crate) fn glm_matmul_iq3_xxs_impl(
        &self,
        w: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self.ensure_glm_matmul_iq3_xxs_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq3xxs_grid_buf();
        let ks = self.ensure_glm_iq_ksigns_buf();
        self.glm_matmul_iq_dispatch(
            &pipeline,
            w,
            x,
            rows,
            d_in,
            d_out,
            98,
            &grid_buf,
            Some(&ks),
            5,
            "glm_matmul_iq3_xxs_impl",
        )
    }
    /// Batched IQ2_XXS matmul; bit-identical to per-row glm_matvec_iq2_xxs.
    pub(crate) fn glm_matmul_iq2_xxs_impl(
        &self,
        w: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self.ensure_glm_matmul_iq2_xxs_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq2xxs_grid_buf();
        let ks = self.ensure_glm_iq_ksigns_buf();
        self.glm_matmul_iq_dispatch(
            &pipeline,
            w,
            x,
            rows,
            d_in,
            d_out,
            66,
            &grid_buf,
            Some(&ks),
            5,
            "glm_matmul_iq2_xxs_impl",
        )
    }

    /// Shared batched i-quant matmul dispatch (flattened rows·d_out grid).
    #[allow(clippy::too_many_arguments)]
    fn glm_matmul_iq_dispatch(
        &self,
        pipeline: &metal::ComputePipelineState,
        w_bytes: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
        blk_bytes: usize,
        grid_buf: &metal::Buffer,
        ksigns: Option<&metal::Buffer>,
        base: u64,
        label: &str,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            rows > 0 && d_in > 0 && d_out > 0,
            "glm_matmul_iq: empty dims"
        );
        anyhow::ensure!(d_in % 256 == 0, "glm_matmul_iq: d_in {d_in} % 256 != 0");
        anyhow::ensure!(
            x.len() == rows * d_in,
            "glm_matmul_iq: x {} != rows*d_in",
            x.len()
        );
        let n_blk = d_in / 256;
        anyhow::ensure!(
            w_bytes.len() == d_out * n_blk * blk_bytes,
            "glm_matmul_iq: w_bytes len"
        );
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, rows * d_out);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, grid_buf, 0);
        if let Some(ks) = ksigns {
            crate::macos::cc_sb(enc, 4, ks, 0);
        }
        let (di, dou, rw) = (d_in as u32, d_out as u32, rows as u32);
        enc.set_bytes(base, 4, &di as *const _ as *const _);
        enc.set_bytes(base + 1, 4, &dou as *const _ as *const _);
        enc.set_bytes(base + 2, 4, &rw as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((rows * d_out) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, label);
        Ok(unsafe { read_buffer::<f32>(&out_buf, rows * d_out) })
    }

    // ───────── matvec Q8_0 / Q5_K (GPU inline dequant — P1 dense lever) ─────────
    //
    // Kills the ~70 GB f32 weight cache: the dense projections (o_proj/q_a/q_b/kv_a/
    // indexer/shared) are Q8_0 (34 B/32 w) or Q5_K (176 B/256 w). Read the quantized
    // blocks ON-DEVICE (no f32 materialized or uploaded), one threadgroup/row +
    // simd-reduce like the IQ kernels. Math is line-for-line
    // `glm5_stream::{dequant_q8_0, dequant_q5_k}`.

    pub(crate) fn ensure_glm_matvec_q8_0_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q8_0_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_q8_0(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    uint n_blk = d_in / 32u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 34ul;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 34ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        uint kbase = b * 32u;\n\
        for (uint k = 0u; k < 32u; k++) {\n\
            int q = (int)(char)blk[2u + k];\n\
            acc += d * (float)q * x[kbase + k];\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q8_0 compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q8_0", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q8_0 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q8_0 pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q8_0_pipeline.set(pso);
        Ok(self.glm_matvec_q8_0_pipeline.get().unwrap())
    }

    /// Native F16 batched matmul (prefill): `out[r,o] = sum_k half(W[o,k]) * x[r,k]`.
    ///
    /// Decode needs only the matvec above; prefill goes through
    /// `encode_glm_matmul_qk`, which has its own per-type dispatch. Both must accept F16
    /// or the model loads, enables the fast decode path, and then fails on the first
    /// prompt with "unsupported type F16".
    pub(crate) fn ensure_glm_matmul_f16_pipeline(
        &self,
    ) -> anyhow::Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_f16_pipeline.get() {
            return Ok(p);
        }
        let src = r###"#include <metal_stdlib>
using namespace metal;
kernel void glm_matmul_f16(
    device const half  *w      [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device       float *out    [[buffer(2)]],
    constant     uint  &d_in   [[buffer(3)]],
    constant     uint  &d_out  [[buffer(4)]],
    constant     uint  &rows   [[buffer(5)]],
    uint  gid  [[threadgroup_position_in_grid]],
    uint  lid  [[thread_position_in_threadgroup]],
    uint  tcnt [[threads_per_threadgroup]])
{
    // `Mma::None` dispatches a flat (rows*d_out) 1-D grid, so both indices come
    // out of a scalar group id -- same convention as the q8_0/q4_K matmuls. A 2-D
    // grid here silently reads gid.y == 0 and recomputes row 0 for every output.
    uint o = gid % d_out;
    uint r = gid / d_out;
    if (o >= d_out || r >= rows) return;
    device const half  *wr = w + (ulong)o * (ulong)d_in;
    device const float *xr = x + (ulong)r * (ulong)d_in;
    float acc = 0.0f;
    for (uint k = lid; k < d_in; k += tcnt) {
        acc += (float)wr[k] * xr[k];
    }
    threadgroup float red[1024];
    red[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {
        if (lid < s) { red[lid] += red[lid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) { out[(ulong)r * (ulong)d_out + o] = red[0]; }
}
"###;
        let opts = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &opts)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16 compile failed: {}", e))?;
        let func = lib
            .get_function("glm_matmul_f16", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16 pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_f16_pipeline.set(pso);
        Ok(self.glm_matmul_f16_pipeline.get().unwrap())
    }

    /// Native F16 matvec: `out[row] = sum_k half(W[row,k]) * x[k]`.
    ///
    /// The quantised matvecs above all dequantise a block before accumulating; F16 needs
    /// none of that, so the kernel is a straight strided dot product with a threadgroup
    /// reduction. Adding it is what lets the fused single-command-buffer decode accept an
    /// F16 GGUF: without it, `encode_glm_matvec_qk` bails on the type and the whole decode
    /// falls back to the per-op path, measured at 0.125 tok/s vs llama.cpp 13.08.
    /// The GENERATED f16 matvec, emitted by `mlir_to_msl` from a tile-level MLIR module
    /// (load x load -> cast -> mul -> reduce_sum -> store) via `cutile_bridge`.
    ///
    /// Not a hand-copied body: the expression, the operand roles (which buffer is indexed
    /// per row vs shared), and the buffer types are all composed from that module's SSA
    /// dataflow. Swapping the multiply's operands upstream swaps them here, which is the
    /// property a name-keyed lookup cannot have.
    ///
    /// Its ABI is deliberately simpler than the hand-written `mul_mv_f16_f32_4`: three
    /// buffers plus `num_elements`, one output row per threadgroup, flat threads. It is
    /// dispatched accordingly by `matvec_f16_generated`, so an A/B measures the kernels
    /// rather than a mismatched dispatch.
    ///
    /// nsg/nxpsg are declared as function constants 600/601 so this kernel sits on the
    /// same tuning surface the hand-written one exposes.
    /// The GENERATED elementwise add, emitted by `mlir_to_msl` from Grout's `add_vec_f16`
    /// via `cutile_bridge`. Composed from the module's op chain by the ElementwiseChain
    /// path, not selected by intrinsic name.
    ///
    /// Same ABI as the hand-written `ensure_glm_vec_add_pipeline` (p0, p1, p2, n@3), so
    /// `encode_glm_vec_add` swaps the pipeline and changes nothing else.
    /// The GENERATED split-half RoPE, emitted by `mlir_to_msl` from Grout's `rope_f16`
    /// shape via `cutile_bridge`.
    ///
    /// Computes BOTH halves in one dispatch, reading the two input halves as partition
    /// cells (0,0) and (0,1) -- the same decomposition Grout writes as
    /// `store(y_lo, [0,0])` / `store(y_hi, [0,1])`, and the same one
    /// `ds4_kernel_qwen_rope_neox` computes as `out[bi]` / `out[bi + hd]`.
    ///
    /// Grout needs `unsafe` for those two stores (26 such sites in `kernels.rs`); the
    /// generated form needs none, because `partition_full_mut` lowers to a per-cell unique
    /// borrow whose disjointness is `thm:partdisj`.
    ///
    /// Takes cos/sin as TABLES rather than computing frequencies internally: expressing
    /// `theta^(-2i/dh)` needs a lane-index primitive that neither the bridge nor the
    /// emitter has today. The caller supplies them.
    pub(crate) fn ensure_qwen_rope_generated_pipeline(
        &self,
        theta: f32,
        dh: usize,
    ) -> anyhow::Result<&metal::ComputePipelineState> {
        // The specialization is per (theta, dh). Both are fixed for a given model, so the
        // OnceLock is correct here; a second model in one process would need a keyed cache.
        if let Some(p) = self.qwen_rope_generated_pipeline.get() {
            return Ok(p);
        }
        // Body composed by mlir_to_msl from the two cell reads; the surrounding index
        // arithmetic mirrors the hand-written kernel so the ABI is unchanged.
        // theta and dh are baked as function constants so the kernel derives its own
        // frequency basis per lane. Metal function constants are scalars -- there is no
        // array form -- but freq[i] is a FUNCTION of two scalars and the lane index, so
        // nothing is lost. This removes the CPU powf/cos/sin loops and both table uploads.
        let theta_fc: f32 = theta;
        let dh_fc: i32 = dh as i32;
        let src = r###"#include <metal_stdlib>
using namespace metal;

#define FC_ROPE 700
constant float   FC_rope_theta [[function_constant(FC_ROPE + 0)]];
constant int32_t FC_rope_dh    [[function_constant(FC_ROPE + 1)]];

kernel void ds4_kernel_qwen_rope_generated(
    device const float *x        [[buffer(0)]],
    device       float *out      [[buffer(1)]],
    constant     uint  &n_heads  [[buffer(2)]],
    constant     uint  &n_tok    [[buffer(3)]],
    constant     uint  &base_pos [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint dh = (uint)FC_rope_dh;
    uint hd = dh / 2u;
    uint per_tok = n_heads * hd;
    if (gid >= n_tok * per_tok) return;
    uint token = gid / per_tok;
    uint rem = gid % per_tok;
    uint i = rem % hd;
    uint bi = token * (n_heads * dh) + (rem / hd) * dh + i;

    // cell (0,0) and cell (0,1) of the head's 1 x hd partition
    float a = x[bi];
    float b = x[bi + hd];
    // Angle is (base_pos + token) * freq -- PER TOKEN. Folding only base_pos in is correct
    // at n_tok=1 and silently wrong for prefill, which is how it failed before.
    float freq = pow(FC_rope_theta, -2.0f * (float)i / (float)dh);
    float ang  = (float)(base_pos + token) * freq;
    float c = cos(ang), s = sin(ang);
    out[bi]      = a * c - b * s;   // y_lo  -> Grout cell [0,0]
    out[bi + hd] = a * s + b * c;   // y_hi  -> Grout cell [0,1]
}
"###;
        let opts = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &opts)
            .map_err(|e| anyhow::anyhow!("generated rope compile failed: {}", e))?;
        let fcv = metal::FunctionConstantValues::new();
        fcv.set_constant_value_at_index(
            &theta_fc as *const _ as *const _,
            metal::MTLDataType::Float,
            700,
        );
        fcv.set_constant_value_at_index(
            &dh_fc as *const _ as *const _,
            metal::MTLDataType::Int,
            701,
        );
        let func = lib
            .get_function("ds4_kernel_qwen_rope_generated", Some(fcv))
            .map_err(|e| anyhow::anyhow!("generated rope lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("generated rope pipeline failed: {}", e))?;
        let _ = self.qwen_rope_generated_pipeline.set(pso);
        Ok(self.qwen_rope_generated_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_vec_add_generated_pipeline(
        &self,
    ) -> anyhow::Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_vec_add_generated_pipeline.get() {
            return Ok(p);
        }
        // Emitted by: dump_msl < add_vec.llvm.mlir  (mlir_to_msl @ 621985c18)
        let src = r###"#include <metal_stdlib>
using namespace metal;

kernel void ds4_kernel_glm_vec_add_generated(
    device const  float* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint& num_elements [[ buffer(3) ]],
    uint tid   [[ thread_position_in_threadgroup ]],
    uint row   [[ threadgroup_position_in_grid ]],
    uint tcount [[ threads_per_threadgroup ]]
)
{
    uint base = row * tcount;
    uint gid = base + tid;
    if (gid < num_elements) p2[gid] = p0[gid] + p1[gid];
}
"###;
        let opts = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &opts)
            .map_err(|e| anyhow::anyhow!("generated vec_add compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_vec_add_generated", None)
            .map_err(|e| anyhow::anyhow!("generated vec_add lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("generated vec_add pipeline failed: {}", e))?;
        let _ = self.glm_vec_add_generated_pipeline.set(pso);
        Ok(self.glm_vec_add_generated_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matvec_f16_generated_pipeline(
        &self,
    ) -> anyhow::Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_f16_generated_pipeline.get() {
            return Ok(p);
        }
        // Emitted by: dump_msl < matvec_f16.llvm.mlir  (mlir_to_msl @ 045688a12)
        let src = r###"#include <metal_stdlib>
using namespace metal;

#define FC_MUL_MV 600
constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];

kernel void ds4_kernel_glm_matvec_f16_generated(
    device const  half* p0 [[ buffer(0) ]],
    device const  float* p1 [[ buffer(1) ]],
    device  float* p2 [[ buffer(2) ]],
    constant uint& num_elements [[ buffer(3) ]],
    uint tid   [[ thread_position_in_threadgroup ]],
    uint row   [[ threadgroup_position_in_grid ]],
    uint tcount [[ threads_per_threadgroup ]]
)
{
    uint base = row * num_elements;

    // Composed matvec: one threadgroup per output row.
    //   p0 is indexed per row (weights), p1 is shared (activations).
    // NSG/NXPSG arrive as function constants 600/601, the same tuning
    // surface the hand-written matvec exposes, so a search harness
    // reaches this kernel identically.
    // NSG/NXPSG are declared so this kernel sits on the same tuning
    // surface as the hand-written matvec, and a caller binding constants
    // 600/601 gets a distinct specialization. They do NOT narrow the
    // accumulate stride: every thread in the threadgroup must read its
    // share, and striding by NSG*32 silently drops lanes above that span
    // (measured max_rel_err 5.7 at NSG=1). In the hand-written kernel NSG
    // selects how many ROWS a threadgroup owns -- a dispatch-geometry
    // choice the caller makes, not one this loop can reinterpret.
    (void)FC_mul_mv_nsg; (void)FC_mul_mv_nxpsg;
    float local_sum = 0.0f;

    if ((num_elements % 4u) == 0u) {
        device const half4* wv = (device const half4*)(p0 + base);
        device const float4* xv = (device const float4*)(p1);
        uint n4 = num_elements / 4u;
        for (uint i = tid; i < n4; i += tcount) {
            float4 a = float4(wv[i]);
            float4 b = xv[i];
            local_sum += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
    } else {
        for (uint i = tid; i < num_elements; i += tcount) {
            local_sum += (float)p0[base + i] * p1[i];
        }
    }
    local_sum = simd_sum(local_sum);
    constexpr uint MAX_SG = 1024 / 32;
    threadgroup float mv_shared[MAX_SG];
    uint simd_lane = tid % 32;
    uint simd_group = tid / 32;
    uint num_sg = (tcount + 31u) / 32u;
    if (simd_group == 0 && simd_lane < MAX_SG) mv_shared[simd_lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0) mv_shared[simd_group] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float v = (simd_lane < num_sg) ? mv_shared[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0) p2[row] = v;
    }
}
"###;
        let opts = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &opts)
            .map_err(|e| anyhow::anyhow!("generated matvec compile failed: {}", e))?;
        // The function constants have no defaults, so bind them explicitly. These are the
        // values the shape heuristic would pick; DS4_F16_MATVEC_NSG overrides for tuning.
        let nsg: i16 = std::env::var("DS4_F16_MATVEC_NSG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let nxpsg: i16 = std::env::var("DS4_F16_MATVEC_NXPSG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let fcv = metal::FunctionConstantValues::new();
        fcv.set_constant_value_at_index(
            &nsg as *const _ as *const _,
            metal::MTLDataType::Short,
            600,
        );
        fcv.set_constant_value_at_index(
            &nxpsg as *const _ as *const _,
            metal::MTLDataType::Short,
            601,
        );
        let func = lib
            .get_function("ds4_kernel_glm_matvec_f16_generated", Some(fcv))
            .map_err(|e| anyhow::anyhow!("generated matvec lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("generated matvec pipeline failed: {}", e))?;
        let _ = self.glm_matvec_f16_generated_pipeline.set(pso);
        Ok(self.glm_matvec_f16_generated_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matvec_f16_pipeline(
        &self,
    ) -> anyhow::Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_f16_pipeline.get() {
            return Ok(p);
        }
        let src = r###"#include <metal_stdlib>
using namespace metal;
kernel void glm_matvec_f16(
    device const half  *w      [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device       float *out    [[buffer(2)]],
    constant     uint  &d_in   [[buffer(3)]],
    constant     uint  &d_out  [[buffer(4)]],
    uint  row  [[threadgroup_position_in_grid]],
    uint  lid  [[thread_position_in_threadgroup]],
    uint  tcnt [[threads_per_threadgroup]])
{
    if (row >= d_out) return;
    device const half *wr = w + (ulong)row * (ulong)d_in;
    float acc = 0.0f;
    for (uint k = lid; k < d_in; k += tcnt) {
        acc += (float)wr[k] * x[k];
    }
    threadgroup float red[1024];
    red[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {
        if (lid < s) { red[lid] += red[lid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) { out[row] = red[0]; }
}
"###;
        let opts = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &opts)
            .map_err(|e| anyhow::anyhow!("glm_matvec_f16 compile failed: {}", e))?;
        let func = lib
            .get_function("glm_matvec_f16", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_f16 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_f16 pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_f16_pipeline.set(pso);
        Ok(self.glm_matvec_f16_pipeline.get().unwrap())
    }

    /// Batched-prefill Q8_0 matmul: `out[r,o] = Σ_b dequant(W[o,b])·x[r,b·32+k]` for
    /// r<rows, o<d_out — a 2D threadgroup grid (d_out × rows). Each (o,r) replicates
    /// glm_matvec_q8_0's strided-block + tree reduction EXACTLY (same tcnt, same
    /// block order) → bit-identical to the per-row matvec, but the `rows` sharing
    /// weight row `o` amortize its quant-byte read through L2.
    pub(crate) fn ensure_glm_matmul_q8_0_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q8_0_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q8_0(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (gid >= rows * d_out) return;\n\
    uint orow = gid % d_out;\n\
    uint brow = gid / d_out;\n\
    uint n_blk = d_in / 32u;\n\
    device const uchar *wr = w + (ulong)orow * (ulong)n_blk * 34ul;\n\
    device const float *xr = x + (ulong)brow * (ulong)d_in;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 34ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        uint kbase = b * 32u;\n\
        for (uint k = 0u; k < 32u; k++) {\n\
            int q = (int)(char)blk[2u + k];\n\
            acc += d * (float)q * xr[kbase + k];\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[(ulong)brow * d_out + orow] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q8_0 compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matmul_q8_0", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q8_0 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q8_0 pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q8_0_pipeline.set(pso);
        Ok(self.glm_matmul_q8_0_pipeline.get().unwrap())
    }

    /// Batched Q8_0 inline-dequant matmul. `w` = Q8_0 weight `[d_out·(d_in/32)·34]`,
    /// `x` = `[rows·d_in]` f32 → `out[rows·d_out]`. Bit-identical to calling
    /// `glm_matvec_q8_0` once per row (same per-output reduction), in ONE dispatch.
    pub(crate) fn glm_matmul_q8_0_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            rows > 0 && d_in > 0 && d_out > 0,
            "glm_matmul_q8_0: empty dims"
        );
        anyhow::ensure!(
            d_in % 32 == 0,
            "glm_matmul_q8_0: d_in {d_in} not a multiple of 32"
        );
        anyhow::ensure!(
            x.len() == rows * d_in,
            "glm_matmul_q8_0: x {} != rows*d_in",
            x.len()
        );
        let n_blk = d_in / 32;
        let expect = d_out * n_blk * 34;
        anyhow::ensure!(
            w_bytes.len() == expect,
            "glm_matmul_q8_0: w_bytes {} != d_out*n_blk*34 ({expect})",
            w_bytes.len()
        );
        let pipeline = self.ensure_glm_matmul_q8_0_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, rows * d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let (di, dou, rw) = (d_in as u32, d_out as u32, rows as u32);
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        enc.set_bytes(5, 4, &rw as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((rows * d_out) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matmul_q8_0_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, rows * d_out) })
    }

    /// Shared batched-matmul dispatch for the K-quant twins. Mirrors
    /// `glm_matmul_q8_0_impl` (1D flattened grid, tcnt from n_blk) but takes the
    /// type's prebuilt pipeline + block geometry. Bit-identical to looping the
    /// matching `glm_matvec_*` per row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_matmul_qk_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
        pipeline: &metal::ComputePipelineState,
        wpb: usize,
        bpb: usize,
        label: &str,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            rows > 0 && d_in > 0 && d_out > 0,
            "glm_matmul_qk: empty dims"
        );
        anyhow::ensure!(
            d_in % wpb == 0,
            "glm_matmul_qk: d_in {d_in} not a multiple of {wpb}"
        );
        anyhow::ensure!(
            x.len() == rows * d_in,
            "glm_matmul_qk: x {} != rows*d_in",
            x.len()
        );
        let n_blk = d_in / wpb;
        let expect = d_out * n_blk * bpb;
        anyhow::ensure!(
            w_bytes.len() == expect,
            "glm_matmul_qk: w_bytes {} != d_out*n_blk*{bpb} ({expect})",
            w_bytes.len()
        );
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, rows * d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let (di, dou, rw) = (d_in as u32, d_out as u32, rows as u32);
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        enc.set_bytes(5, 4, &rw as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((rows * d_out) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, label);
        Ok(unsafe { read_buffer::<f32>(&out_buf, rows * d_out) })
    }

    pub(crate) fn ensure_glm_matvec_q5_k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q5_k_pipeline.get() {
            return Ok(p);
        }
        // block_q5_K (176 B / 256 w): d(half) dmin(half) scales[12] qh[32] qs[128].
        // 8 sub-blocks of 32; 6-bit (sc,mn) via q4k_get_scale_min; nibble + qh hi-bit.
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_q5_k(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (row >= d_out) return;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 176ul;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 176ul;\n\
        ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
        float d = (float)as_type<half>(db);\n\
        float dmin = (float)as_type<half>(mb);\n\
        device const uchar *scales = blk + 4;\n\
        device const uchar *qh = blk + 16;\n\
        device const uchar *qs = blk + 48;\n\
        uint kbase = b * 256u;\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            float dl = d * (float)sc;\n\
            float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            uint hi = isb & 1u;\n\
            uint base = kbase + isb * 32u;\n\
            for (uint k = 0u; k < 32u; k++) {\n\
                uint nib = (hi == 0u) ? (uint)(q[k] & 0xFu) : (uint)(q[k] >> 4);\n\
                uint h = ((uint)qh[k] >> isb) & 1u;\n\
                float wv = dl * (float)(nib + (h << 4)) - ml;\n\
                acc += wv * x[base + k];\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q5_k compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q5_k", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q5_k lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q5_k pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q5_k_pipeline.set(pso);
        Ok(self.glm_matvec_q5_k_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matvec_q4_k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q4_k_pipeline.get() {
            return Ok(p);
        }
        // block_q4_K (144 B / 256 w): d(half) dmin(half) scales[12] qs[128]. Like
        // Q5_K but no qh high-bit — 4-bit nibbles only.
        //
        // Thread partition is env-selectable (DS4_Q4K_WIDE, default ON). The legacy
        // path strides one thread per 256-weight BLOCK, so a hidden=1536 matvec has
        // only n_blk=6 blocks ⇒ the dispatch caps at tcnt=8 threads/tg = a quarter of
        // a 32-lane SIMD (24 lanes idle). WIDE strides one thread per 32-weight
        // SUB-BLOCK (8× more work items ⇒ tcnt fills ≥1 full SIMD), which is where the
        // decode is actually bound (occupancy, not dequant ALU — f16 math was neutral).
        // Same f32 accumulation; DS4_Q4K_WIDE=0 reverts to the block-strided loop.
        let wide = std::env::var("DS4_Q4K_WIDE").as_deref() != Ok("0");
        let loop_body = if wide {
            "    uint total_sb = n_blk * 8u;\n\
    for (uint sbid = lid; sbid < total_sb; sbid += tcnt) {\n\
        uint b = sbid >> 3; uint isb = sbid & 7u;\n\
        device const uchar *blk = wr + (ulong)b * 144ul;\n\
        ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
        float d = (float)as_type<half>(db);\n\
        float dmin = (float)as_type<half>(mb);\n\
        device const uchar *scales = blk + 4;\n\
        device const uchar *qs = blk + 16;\n\
        uchar sc, mn;\n\
        if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
        else {\n\
            sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
            mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
        }\n\
        float dl = d * (float)sc;\n\
        float ml = dmin * (float)mn;\n\
        device const uchar *q = qs + (isb / 2u) * 32u;\n\
        uint hi = isb & 1u;\n\
        uint base = b * 256u + isb * 32u;\n\
        for (uint k = 0u; k < 32u; k++) {\n\
            uint nib = (hi == 0u) ? (uint)(q[k] & 0xFu) : (uint)(q[k] >> 4);\n\
            float wv = dl * (float)nib - ml;\n\
            acc += wv * x[base + k];\n\
        }\n\
    }\n"
        } else {
            "    for (uint b = lid; b < n_blk; b += tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 144ul;\n\
        ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
        float d = (float)as_type<half>(db);\n\
        float dmin = (float)as_type<half>(mb);\n\
        device const uchar *scales = blk + 4;\n\
        device const uchar *qs = blk + 16;\n\
        uint kbase = b * 256u;\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            float dl = d * (float)sc;\n\
            float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            uint hi = isb & 1u;\n\
            uint base = kbase + isb * 32u;\n\
            for (uint k = 0u; k < 32u; k++) {\n\
                uint nib = (hi == 0u) ? (uint)(q[k] & 0xFu) : (uint)(q[k] >> 4);\n\
                float wv = dl * (float)nib - ml;\n\
                acc += wv * x[base + k];\n\
            }\n\
        }\n\
    }\n"
        };
        let src = format!(
            "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_q4_k(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {{\n\
    if (row >= d_out) return;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * 144ul;\n\
    float acc = 0.0f;\n\
{loop_body}\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {{\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }}\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}}\n",
            loop_body = loop_body
        );
        let src = src.as_str();
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q4_k", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q4_k_pipeline.set(pso);
        Ok(self.glm_matvec_q4_k_pipeline.get().unwrap())
    }

    /// SIMD-geometry Q4_K matvec pipeline (llama.cpp `mul_mv_q4_K` shape). One simdgroup
    /// (32 lanes) per row-group of `NR0` output rows; each lane strides 32-weight
    /// sub-blocks; `simd_sum` finalize replaces our threadgroup-scratch log-tree
    /// reduction (no threadgroup memory, no barrier). `NR0` rows share the `x` load.
    /// Scale unpack is byte-identical to the bit-exact WIDE kernel. `DS4_Q4K_SIMD`.
    pub(crate) fn ensure_glm_matvec_q4_k_simd_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q4_k_simd_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define NR0 2u\n\
kernel void ds4_kernel_glm_matvec_q4_k_simd(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  grp [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]]) {\n\
    uint first_row = grp * NR0;\n\
    uint n_blk = d_in / 256u;\n\
    float acc[NR0];\n\
    for (uint r = 0u; r < NR0; r++) acc[r] = 0.0f;\n\
    uint total_sb = n_blk * 8u;\n\
    for (uint sbid = lid; sbid < total_sb; sbid += 32u) {\n\
        uint b = sbid >> 3; uint isb = sbid & 7u;\n\
        uint hi = isb & 1u;\n\
        uint qoff = (isb / 2u) * 32u;\n\
        uint base = b * 256u + isb * 32u;\n\
        float xv[32];\n\
        for (uint k = 0u; k < 32u; k++) xv[k] = x[base + k];\n\
        for (uint r = 0u; r < NR0; r++) {\n\
            uint row = first_row + r;\n\
            if (row >= d_out) break;\n\
            device const uchar *wr = w + (ulong)row * (ulong)n_blk * 144ul;\n\
            device const uchar *blk = wr + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float d = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(mb);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            float dl = d * (float)sc;\n\
            float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + qoff;\n\
            float part = 0.0f;\n\
            for (uint k = 0u; k < 32u; k++) {\n\
                uint nib = (hi == 0u) ? (uint)(q[k] & 0xFu) : (uint)(q[k] >> 4);\n\
                part += (dl * (float)nib - ml) * xv[k];\n\
            }\n\
            acc[r] += part;\n\
        }\n\
    }\n\
    for (uint r = 0u; r < NR0; r++) {\n\
        uint row = first_row + r;\n\
        float sum_all = simd_sum(acc[r]);\n\
        if (lid == 0u && row < d_out) out[row] = sum_all;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_simd compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q4_k_simd", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_simd lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_simd pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q4_k_simd_pipeline.set(pso);
        Ok(self.glm_matvec_q4_k_simd_pipeline.get().unwrap())
    }

    /// Faithful port of llama.cpp `kernel_mul_mv_q4_K_f32_impl` (ggml-metal.metal):
    /// 32-lane simdgroup, NR0=2 rows, uint16_t vectorized nibble loads + float4
    /// accumulators + simd_sum finalize. Grid: NSG=2 simdgroups/tg × NR0=2 rows =
    /// 4 rows/tg. Launched with 64 threads/tg (2 simdgroups). `DS4_Q4K_LLAMA`.
    pub(crate) fn ensure_glm_matvec_q4_k_llama_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q4_k_llama_pipeline.get() {
            return Ok(p);
        }
        let src = "#include <metal_stdlib>\nusing namespace metal;\n#define QK_K 256\n#define NR0 2\n#define NSG 2\nkernel void ds4_kernel_glm_matvec_q4_k_llama(\n        device const uchar *src0  [[buffer(0)]],\n        device const float *src1  [[buffer(1)]],\n        device float       *dst   [[buffer(2)]],\n        constant uint      &d_in  [[buffer(3)]],\n        constant uint      &d_out [[buffer(4)]],\n        uint3 tgpig [[threadgroup_position_in_grid]],\n        ushort tiisg [[thread_index_in_simdgroup]],\n        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n    const ushort kmask1 = 0x3f3f;\n    const ushort kmask2 = 0x0f0f;\n    const ushort kmask3 = 0xc0c0;\n    const short ix = tiisg/8;\n    const short it = tiisg%8;\n    const short iq = it/4;\n    const short ir = it%4;\n    const int nb = d_in/QK_K;\n    const int r0 = tgpig.x;\n    const int first_row = (r0 * NSG + sgitg) * NR0;\n    const ulong row_stride = (ulong)nb * 144ul;\n    device const uchar *x0 = src0 + (ulong)first_row * row_stride;\n    device const float *y = src1;\n    float yl[16];\n    float yh[16];\n    float sumf[NR0] = {0.f};\n    device const float *y4 = y + ix * QK_K + 64 * iq + 8 * ir;\n    ushort sc16[4];\n    thread const uchar *sc8 = (thread const uchar *)sc16;\n    for (int ib = ix; ib < nb; ib += 4) {\n        float4 sumy = {0.f,0.f,0.f,0.f};\n        for (short i = 0; i < 8; ++i) {\n            yl[i+0]=y4[i+0]; sumy[0]+=yl[i+0];\n            yl[i+8]=y4[i+32]; sumy[1]+=yl[i+8];\n            yh[i+0]=y4[i+128]; sumy[2]+=yh[i+0];\n            yh[i+8]=y4[i+160]; sumy[3]+=yh[i+8];\n        }\n        device const uchar *blk0 = x0 + (ulong)ib * 144ul;\n        for (short row = 0; row < NR0; row++) {\n            device const uchar *blk = blk0 + (ulong)row * row_stride;\n            device const half *dh = (device const half *)blk;\n            device const ushort *sc = (device const ushort *)(blk + 4) + iq;\n            device const ushort *q1 = (device const ushort *)(blk + 16) + 16*iq + 4*ir;\n            sc16[0] = sc[0] & kmask1;\n            sc16[1] = sc[2] & kmask1;\n            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);\n            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);\n            device const ushort *q2 = q1 + 32;\n            float4 acc1 = {0.f,0.f,0.f,0.f};\n            float4 acc2 = {0.f,0.f,0.f,0.f};\n            for (short i = 0; i < 4; ++i) {\n                acc1[0] += yl[2*i+0]*(q1[i]&0x000F);\n                acc1[1] += yl[2*i+1]*(q1[i]&0x0F00);\n                acc1[2] += yl[2*i+8]*(q1[i]&0x00F0);\n                acc1[3] += yl[2*i+9]*(q1[i]&0xF000);\n                acc2[0] += yh[2*i+0]*(q2[i]&0x000F);\n                acc2[1] += yh[2*i+1]*(q2[i]&0x0F00);\n                acc2[2] += yh[2*i+8]*(q2[i]&0x00F0);\n                acc2[3] += yh[2*i+9]*(q2[i]&0xF000);\n            }\n            float dall = (float)dh[0];\n            float dmin = (float)dh[1];\n            sumf[row] += dall * ((acc1[0] + 1.f/256.f*acc1[1])*sc8[0] +\n                                 (acc1[2] + 1.f/256.f*acc1[3])*sc8[1]*1.f/16.f +\n                                 (acc2[0] + 1.f/256.f*acc2[1])*sc8[4] +\n                                 (acc2[2] + 1.f/256.f*acc2[3])*sc8[5]*1.f/16.f) -\n                         dmin * (sumy[0]*sc8[2] + sumy[1]*sc8[3] + sumy[2]*sc8[6] + sumy[3]*sc8[7]);\n        }\n        y4 += 4 * QK_K;\n    }\n    for (short row = 0; row < NR0; ++row) {\n        float tot = simd_sum(sumf[row]);\n        if (tiisg == 0 && (uint)(first_row + row) < d_out) dst[first_row + row] = tot;\n    }\n}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("q4_k_llama compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q4_k_llama", None)
            .map_err(|e| anyhow::anyhow!("q4_k_llama lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("q4_k_llama pipeline failed: {}", e))?;
        let _ = self.glm_matvec_q4_k_llama_pipeline.set(pso);
        Ok(self.glm_matvec_q4_k_llama_pipeline.get().unwrap())
    }

    /// Dispatch the llama-port kernel. Grid = ceil(d_out/(NSG*NR0)) tgs, 64 threads.
    pub(crate) fn glm_matvec_q4_k_llama(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(d_in % 256 == 0, "q4k_llama: d_in not mult 256");
        let n_blk = d_in / 256;
        anyhow::ensure!(
            w_bytes.len() == d_out * n_blk * 144,
            "q4k_llama: w size mismatch"
        );
        let pipeline = self.ensure_glm_matvec_q4_k_llama_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let rows_per_tg = 2 * 2; // NSG * NR0
        let n_tg = (d_out + rows_per_tg - 1) / rows_per_tg;
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_tg as u64, 1, 1),
            metal::MTLSize::new(64, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_q4_k_llama");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    /// Amortized bench: dispatch the llama-port kernel `reps` times into ONE cmd_buf,
    /// then commit+wait once. Matches test-backend-ops methodology -> true kernel
    /// bandwidth without per-call commit tax. Returns elapsed seconds.
    pub(crate) fn bench_q4k_llama_amortized(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
        reps: usize,
    ) -> Result<f64> {
        let d_in = x.len();
        let n_blk = d_in / 256;
        let pipeline = self.ensure_glm_matvec_q4_k_llama_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let n_tg = (d_out + 4 - 1) / 4;
        let _ = n_blk;
        let t = std::time::Instant::now();
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        for _ in 0..reps {
            crate::macos::cc_dispatch_barrier();
            enc.dispatch_thread_groups(
                metal::MTLSize::new(n_tg as u64, 1, 1),
                metal::MTLSize::new(64, 1, 1),
            );
        }
        crate::macos::end_shared_compute_enc(enc);
        cmd_buf.commit();
        cmd_buf.wait_until_completed();
        Ok(t.elapsed().as_secs_f64())
    }

    /// Amortized bench streaming DISTINCT weights (like the real decode: every dispatch
    /// a different weight, exceeding cache). `ws` = distinct weight byte-blobs, all same
    /// (d_in,d_out). One cb, GPU-busy via GPUEndTime-GPUStartTime. Returns GPU-busy secs.
    pub(crate) fn bench_q4k_r_distinct_gpu_accum(
        &self,
        ws: &[Vec<u8>],
        x: &[f32],
        d_out: usize,
        accum: bool,
    ) -> Result<f64> {
        use metal::foreign_types::ForeignTypeRef;
        let d_in = x.len();
        let pipeline = self.ensure_glm_matvec_q4_k_r_pipeline()?.to_owned();
        let wbufs: Vec<_> = ws.iter().map(|w| self.cached_q8_0_raw_buffer(w)).collect();
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let bias_buf = new_input_buffer(&self.device, &vec![0.0f32; d_out]);
        let n_tg = (d_out + 8 - 1) / 8;
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        let flags: u32 = if accum { 2 } else { 0 };
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_sb(enc, 5, &bias_buf, 0);
        enc.set_bytes(6, 4, &flags as *const _ as *const _);
        for wb in &wbufs {
            crate::macos::cc_sb(enc, 0, wb, 0);
            crate::macos::cc_dispatch_barrier();
            enc.dispatch_thread_groups(
                metal::MTLSize::new(n_tg as u64, 1, 1),
                metal::MTLSize::new(64, 1, 1),
            );
        }
        crate::macos::end_shared_compute_enc(enc);
        cmd_buf.commit();
        cmd_buf.wait_until_completed();
        let (st, e): (f64, f64) = unsafe {
            use objc::runtime::Object;
            use objc::{msg_send, sel, sel_impl};
            let p: *mut Object = std::mem::transmute(cmd_buf.as_ptr());
            (msg_send![p, GPUStartTime], msg_send![p, GPUEndTime])
        };
        Ok((e - st).max(0.0))
    }

    pub(crate) fn bench_q4k_r_distinct_gpu(
        &self,
        ws: &[Vec<u8>],
        x: &[f32],
        d_out: usize,
    ) -> Result<f64> {
        use metal::foreign_types::ForeignTypeRef;
        let d_in = x.len();
        let pipeline = self.ensure_glm_matvec_q4_k_r_pipeline()?.to_owned();
        let wbufs: Vec<_> = ws.iter().map(|w| self.cached_q8_0_raw_buffer(w)).collect();
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let bias_buf = new_input_buffer(&self.device, &vec![0.0f32; d_out]);
        let n_tg = (d_out + 8 - 1) / 8;
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        let flags = 0u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_sb(enc, 5, &bias_buf, 0);
        enc.set_bytes(6, 4, &flags as *const _ as *const _);
        for wb in &wbufs {
            crate::macos::cc_sb(enc, 0, wb, 0);
            crate::macos::cc_dispatch_barrier();
            enc.dispatch_thread_groups(
                metal::MTLSize::new(n_tg as u64, 1, 1),
                metal::MTLSize::new(64, 1, 1),
            );
        }
        crate::macos::end_shared_compute_enc(enc);
        cmd_buf.commit();
        cmd_buf.wait_until_completed();
        let (st, e): (f64, f64) = unsafe {
            use objc::runtime::Object;
            use objc::{msg_send, sel, sel_impl};
            let p: *mut Object = std::mem::transmute(cmd_buf.as_ptr());
            (msg_send![p, GPUStartTime], msg_send![p, GPUEndTime])
        };
        Ok((e - st).max(0.0))
    }

    /// Amortized bench for the current decode simd kernel (matvec_q4_k_r).
    pub(crate) fn bench_q4k_r_amortized(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
        reps: usize,
    ) -> Result<f64> {
        let d_in = x.len();
        let pipeline = self.ensure_glm_matvec_q4_k_r_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let bias_buf = new_input_buffer(&self.device, &vec![0.0f32; d_out]);
        // N_R0 and NSG are #define'd in the kernel; grid = ceil(d_out/(NSG*N_R0)), 32*NSG threads.
        // Use the same geometry the decode uses: read the #defines indirectly via a safe guess.
        let rows_per_tg = 8usize; // NSG*N_R0 (matches the _r kernel defaults)
        let n_tg = (d_out + rows_per_tg - 1) / rows_per_tg;
        let threads = 32u64 * 2; // 32 * NSG
        let t = std::time::Instant::now();
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        let flags = 0u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_sb(enc, 5, &bias_buf, 0);
        enc.set_bytes(6, 4, &flags as *const _ as *const _);
        for _ in 0..reps {
            crate::macos::cc_dispatch_barrier();
            enc.dispatch_thread_groups(
                metal::MTLSize::new(n_tg as u64, 1, 1),
                metal::MTLSize::new(threads, 1, 1),
            );
        }
        crate::macos::end_shared_compute_enc(enc);
        cmd_buf.commit();
        cmd_buf.wait_until_completed();
        Ok(t.elapsed().as_secs_f64())
    }

    /// Same, for the WIDE kernel (tcnt threads, grid=d_out).
    pub(crate) fn bench_q4k_wide_amortized(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
        reps: usize,
    ) -> Result<f64> {
        let d_in = x.len();
        let n_blk = d_in / 256;
        let pipeline = self.ensure_glm_matvec_q4_k_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let t = std::time::Instant::now();
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        for _ in 0..reps {
            crate::macos::cc_dispatch_barrier();
            enc.dispatch_thread_groups(
                metal::MTLSize::new(d_out as u64, 1, 1),
                metal::MTLSize::new(tcnt, 1, 1),
            );
        }
        crate::macos::end_shared_compute_enc(enc);
        cmd_buf.commit();
        cmd_buf.wait_until_completed();
        Ok(t.elapsed().as_secs_f64())
    }

    /// SIMD-geometry Q4_K dispatch: grid = ceil(d_out / NR0) threadgroups, 32 threads each.
    /// Mirrors the weight-buffer path of `glm_matvec_qk` (no-copy resident `w_buf`).
    fn glm_matvec_q4_k_simd(&self, w_bytes: &[u8], x: &[f32], d_out: usize) -> Result<Vec<f32>> {
        const NR0: usize = 2;
        let d_in = x.len();
        anyhow::ensure!(d_in % 256 == 0, "q4k_simd: d_in {d_in} not mult of 256");
        let n_blk = d_in / 256;
        anyhow::ensure!(
            w_bytes.len() == d_out * n_blk * 144,
            "q4k_simd: w_bytes size mismatch"
        );
        let pipeline = self.ensure_glm_matvec_q4_k_simd_pipeline()?.to_owned();
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);
        let n_groups = (d_out + NR0 - 1) / NR0;
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_groups as u64, 1, 1),
            metal::MTLSize::new(32, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_q4_k_simd");
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    /// Qwen-parity Phase 1: register-blocked `simd_sum` Q4_K matvec — the llama.cpp
    /// `mul_mv_q` shape (NSG=2 simdgroups × N_R0=4 rows = 8 output rows / threadgroup;
    /// each of the 32 lanes strides the 32-weight sub-blocks along K; `simd_sum` reduces
    /// each row with NO threadgroup barrier or scratch). Dequant is byte-identical to
    /// `ensure_glm_matvec_q4_k_pipeline` (same `d·sc·nib − dmin·mn`); only the reduction
    /// and occupancy differ, so results are argmax-identical (accumulation order differs).
    /// Attacks the measured dispatch/occupancy bound. Opt-in via `DS4_MATVEC_SIMD=1`;
    /// certify with `DS4_QWEN_FAST=verify` before default-on.
    /// F3 fused Q/K/V tri-output Q4_K (emitted MulMvQkvQ4KF32).
    /// p0=q_w, p1=k_w, p2=v_w, p3=x, p4=q_out, p5=k_out, p6=v_out;
    /// uniforms ne00(=D), n_q, n_kv, nb01. NSG=2,NR0=2.
    pub(crate) fn ensure_glm_qkv_q4k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_qkv_q4k_pipeline.get() {
            return Ok(p);
        }
        // DS4_GROUT_MLP=1 swaps in the kernel emitted by mlir_to_msl from Grout's
        // cuTile source via cutile_bridge. Same name, same 4-buffer/3-uniform ABI,
        // so the encode path is unchanged and the A/B isolates the kernel.
        let src = if std::env::var("DS4_GROUT_MLP").as_deref() == Ok("1") {
            r###"#include <metal_stdlib>
using namespace metal;

kernel void ds4_kernel_mul_mv_gate_up_swiglu_q4_K_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device  char* p3 [[ buffer(3) ]],
    constant uint&  ne00            [[ buffer(4) ]],
    constant uint&  ne0             [[ buffer(5) ]],
    constant uint&  nb01            [[ buffer(6) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{

    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 2;          // N_R0_Q4_K
    constexpr int   QK_K = 256;
    constexpr uint  Q4K_BLOCK_BYTES = 144u;
    constexpr uint16_t KMASK1 = 0x3f3f;
    constexpr uint16_t KMASK2 = 0x0f0f;
    constexpr uint16_t KMASK3 = 0xc0c0;

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    // Dense: no ids/token demux. gate_w=p0, up_w=p1, x=p2 (contiguous [D]).
    device const char  * xg_base_0 = p0;
    device const char  * xu_base_0 = p1;
    device const float * y         = (device const float *)p2;

    const int nb = (int)ne00 / QK_K;
    const int r0 = (int)tgpig.x;
    const int first_row = (r0 * NSG + (int)sgitg) * NR0;

    device const char  * xg_base = xg_base_0 + (uint64_t)first_row * (uint64_t)nb01;
    device const char  * xu_base = xu_base_0 + (uint64_t)first_row * (uint64_t)nb01;

    const short ix = (short)(tiisg / 8);
    const short it = (short)(tiisg % 8);
    const short iq = (short)(it / 4);
    const short ir = (short)(it % 4);

    device const float * y4 = y + (int)ix * QK_K + 64 * (int)iq + 8 * (int)ir;

    float yl[16];
    float yh[16];
    float sumg[NR0]; float sumu[NR0];
    for (short _i = 0; _i < NR0; ++_i) { sumg[_i] = 0.0f; sumu[_i] = 0.0f; }

    uint16_t sc16g[4];
    uint16_t sc16u[4];
    thread const uchar * sc8g = (thread const uchar *)sc16g;
    thread const uchar * sc8u = (thread const uchar *)sc16u;

    for (int ib = (int)ix; ib < nb; ib += 4) {
        float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        device const uint16_t * scg = (device const uint16_t *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1g = (device const uint16_t *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dhg = (device const half     *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);
        device const uint16_t * scu = (device const uint16_t *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1u = (device const uint16_t *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dhu = (device const half     *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);

        for (short row = 0; row < NR0; ++row) {
            sc16g[0] = scg[0] & KMASK1;
            sc16g[1] = scg[2] & KMASK1;
            sc16g[2] = ((scg[4] >> 0) & KMASK2) | ((scg[0] & KMASK3) >> 2);
            sc16g[3] = ((scg[4] >> 4) & KMASK2) | ((scg[2] & KMASK3) >> 2);
            sc16u[0] = scu[0] & KMASK1;
            sc16u[1] = scu[2] & KMASK1;
            sc16u[2] = ((scu[4] >> 0) & KMASK2) | ((scu[0] & KMASK3) >> 2);
            sc16u[3] = ((scu[4] >> 4) & KMASK2) | ((scu[2] & KMASK3) >> 2);

            device const uint16_t * q2g = q1g + 32;
            device const uint16_t * q2u = q1u + 32;

            float4 accg1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accg2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accu1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accu2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (short i = 0; i < 4; ++i) {
                accg1[0] += yl[2 * i + 0] * (float)(q1g[i] & 0x000F);
                accg1[1] += yl[2 * i + 1] * (float)(q1g[i] & 0x0F00);
                accg1[2] += yl[2 * i + 8] * (float)(q1g[i] & 0x00F0);
                accg1[3] += yl[2 * i + 9] * (float)(q1g[i] & 0xF000);
                accg2[0] += yh[2 * i + 0] * (float)(q2g[i] & 0x000F);
                accg2[1] += yh[2 * i + 1] * (float)(q2g[i] & 0x0F00);
                accg2[2] += yh[2 * i + 8] * (float)(q2g[i] & 0x00F0);
                accg2[3] += yh[2 * i + 9] * (float)(q2g[i] & 0xF000);
                accu1[0] += yl[2 * i + 0] * (float)(q1u[i] & 0x000F);
                accu1[1] += yl[2 * i + 1] * (float)(q1u[i] & 0x0F00);
                accu1[2] += yl[2 * i + 8] * (float)(q1u[i] & 0x00F0);
                accu1[3] += yl[2 * i + 9] * (float)(q1u[i] & 0xF000);
                accu2[0] += yh[2 * i + 0] * (float)(q2u[i] & 0x000F);
                accu2[1] += yh[2 * i + 1] * (float)(q2u[i] & 0x0F00);
                accu2[2] += yh[2 * i + 8] * (float)(q2u[i] & 0x00F0);
                accu2[3] += yh[2 * i + 9] * (float)(q2u[i] & 0xF000);
            }

            sumg[row] += (float)dhg[0] * ((accg1[0] + (1.0f/256.0f) * accg1[1]) * (float)sc8g[0] +
                                          (accg1[2] + (1.0f/256.0f) * accg1[3]) * (float)sc8g[1] * (1.0f/16.0f) +
                                          (accg2[0] + (1.0f/256.0f) * accg2[1]) * (float)sc8g[4] +
                                          (accg2[2] + (1.0f/256.0f) * accg2[3]) * (float)sc8g[5] * (1.0f/16.0f)) -
                         (float)dhg[1] * ((float)sumy[0] * (float)sc8g[2] + (float)sumy[1] * (float)sc8g[3] +
                                          (float)sumy[2] * (float)sc8g[6] + (float)sumy[3] * (float)sc8g[7]);
            sumu[row] += (float)dhu[0] * ((accu1[0] + (1.0f/256.0f) * accu1[1]) * (float)sc8u[0] +
                                          (accu1[2] + (1.0f/256.0f) * accu1[3]) * (float)sc8u[1] * (1.0f/16.0f) +
                                          (accu2[0] + (1.0f/256.0f) * accu2[1]) * (float)sc8u[4] +
                                          (accu2[2] + (1.0f/256.0f) * accu2[3]) * (float)sc8u[5] * (1.0f/16.0f)) -
                         (float)dhu[1] * ((float)sumy[0] * (float)sc8u[2] + (float)sumy[1] * (float)sc8u[3] +
                                          (float)sumy[2] * (float)sc8u[6] + (float)sumy[3] * (float)sc8u[7]);

            q1g = (device const uint16_t *)((device const char *)q1g + (uint)nb01);
            scg = (device const uint16_t *)((device const char *)scg + (uint)nb01);
            dhg = (device const half     *)((device const char *)dhg + (uint)nb01);
            q1u = (device const uint16_t *)((device const char *)q1u + (uint)nb01);
            scu = (device const uint16_t *)((device const char *)scu + (uint)nb01);
            dhu = (device const half     *)((device const char *)dhu + (uint)nb01);
        }

        y4 += 4 * QK_K;
    }

    // Dense SwiGLU finalize: consume gate/up in register, write only dst_mid.
    device float * dst_mid_f32 = (device float *)p3;
    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {
            const int out_row = first_row + (int)row;
            const float g = sum_gate;
            const float u = sum_up;
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32[out_row] = silu * u;
        }
    }
    (void)tid;
}

"###
        } else {
            r###"#include <metal_stdlib>
using namespace metal;
kernel void ds4_kernel_mul_mv_qkv_q4_K_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device const  char* p3 [[ buffer(3) ]],
    device  char* p4 [[ buffer(4) ]],
    device  char* p5 [[ buffer(5) ]],
    device  char* p6 [[ buffer(6) ]],
    constant uint&  ne00            [[ buffer(7) ]],
    constant uint&  n_q             [[ buffer(8) ]],
    constant uint&  n_kv            [[ buffer(9) ]],
    constant uint&  nb01            [[ buffer(10) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{

    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 2;          // N_R0_Q4_K
    constexpr int   QK_K = 256;
    constexpr uint  Q4K_BLOCK_BYTES = 144u;
    constexpr uint16_t KMASK1 = 0x3f3f;
    constexpr uint16_t KMASK2 = 0x0f0f;
    constexpr uint16_t KMASK3 = 0xc0c0;

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    const int r0 = (int)tgpig.x;
    const int first_row = (r0 * NSG + (int)sgitg) * NR0;

    // Map first_row -> (matrix weights, output buffer, local out row).
    const int NQ  = (int)n_q;
    const int NKV = (int)n_kv;
    device const char * w_base_0;
    device float * dst_f32;
    int out_base;   // first_row - matrix offset
    int n_rows;     // rows in this matrix
    if (first_row < NQ) {
        w_base_0 = p0; dst_f32 = (device float *)p4; out_base = 0;          n_rows = NQ;
    } else if (first_row < NQ + NKV) {
        w_base_0 = p1; dst_f32 = (device float *)p5; out_base = NQ;         n_rows = NKV;
    } else {
        w_base_0 = p2; dst_f32 = (device float *)p6; out_base = NQ + NKV;    n_rows = NKV;
    }
    const int local_first = first_row - out_base;
    if (local_first >= n_rows) return;

    device const float * y = (device const float *)p3;
    const int nb = (int)ne00 / QK_K;
    device const char * x_base = w_base_0 + (uint64_t)local_first * (uint64_t)nb01;

    const short ix = (short)(tiisg / 8);
    const short it = (short)(tiisg % 8);
    const short iq = (short)(it / 4);
    const short ir = (short)(it % 4);

    device const float * y4 = y + (int)ix * QK_K + 64 * (int)iq + 8 * (int)ir;

    float yl[16];
    float yh[16];
    float sumf[NR0] = { 0.0f, 0.0f };

    uint16_t sc16[4];
    thread const uchar * sc8 = (thread const uchar *)sc16;

    for (int ib = (int)ix; ib < nb; ib += 4) {
        float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        device const uint16_t * sc = (device const uint16_t *)(x_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1 = (device const uint16_t *)(x_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dh = (device const half     *)(x_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);

        for (short row = 0; row < NR0; ++row) {
            sc16[0] = sc[0] & KMASK1;
            sc16[1] = sc[2] & KMASK1;
            sc16[2] = ((sc[4] >> 0) & KMASK2) | ((sc[0] & KMASK3) >> 2);
            sc16[3] = ((sc[4] >> 4) & KMASK2) | ((sc[2] & KMASK3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 acc2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (float)(q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (float)(q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (float)(q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (float)(q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (float)(q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (float)(q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (float)(q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (float)(q2[i] & 0xF000);
            }

            sumf[row] += (float)dh[0] * ((acc1[0] + (1.0f/256.0f) * acc1[1]) * (float)sc8[0] +
                                         (acc1[2] + (1.0f/256.0f) * acc1[3]) * (float)sc8[1] * (1.0f/16.0f) +
                                         (acc2[0] + (1.0f/256.0f) * acc2[1]) * (float)sc8[4] +
                                         (acc2[2] + (1.0f/256.0f) * acc2[3]) * (float)sc8[5] * (1.0f/16.0f)) -
                        (float)dh[1] * ((float)sumy[0] * (float)sc8[2] + (float)sumy[1] * (float)sc8[3] +
                                         (float)sumy[2] * (float)sc8[6] + (float)sumy[3] * (float)sc8[7]);

            q1 = (device const uint16_t *)((device const char *)q1 + (uint)nb01);
            sc = (device const uint16_t *)((device const char *)sc + (uint)nb01);
            dh = (device const half     *)((device const char *)dh + (uint)nb01);
        }

        y4 += 4 * QK_K;
    }

    for (short row = 0; row < NR0 && local_first + (int)row < n_rows; ++row) {
        const float r = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[local_first + (int)row] = r;
        }
    }
    (void)tid;
}
"###
        };
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qkv_q4k compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_mul_mv_qkv_q4_K_f32", None)
            .map_err(|e| anyhow::anyhow!("qkv_q4k lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qkv_q4k pipeline failed: {}", e))?;
        let _ = self.glm_qkv_q4k_pipeline.set(pso);
        Ok(self.glm_qkv_q4k_pipeline.get().unwrap())
    }

    /// F2 rms+gate/up+SwiGLU fused Q4_K (emitted MulMvRmsGateUpSwigluQ4KF32).
    /// p0=gate_w, p1=up_w, p2=norm_w, p3=x, p4=dst_mid; uniforms ne00(=D),
    /// ne0(=INTER), nb01(=q4_K row stride), eps. NSG=2,NR0=2.
    pub(crate) fn ensure_glm_rms_gate_up_swiglu_q4k_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_rms_gate_up_swiglu_q4k_pipeline.get() {
            return Ok(p);
        }
        let src = r###"#include <metal_stdlib>
using namespace metal;
kernel void ds4_kernel_mul_mv_rms_gate_up_swiglu_q4_K_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device const  char* p3 [[ buffer(3) ]],
    device  char* p4 [[ buffer(4) ]],
    constant uint&  ne00            [[ buffer(5) ]],
    constant uint&  ne0             [[ buffer(6) ]],
    constant uint&  nb01            [[ buffer(7) ]],
    constant float& eps             [[ buffer(8) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{

    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 2;          // N_R0_Q4_K
    constexpr int   QK_K = 256;
    constexpr uint  Q4K_BLOCK_BYTES = 144u;
    constexpr uint16_t KMASK1 = 0x3f3f;
    constexpr uint16_t KMASK2 = 0x0f0f;
    constexpr uint16_t KMASK3 = 0xc0c0;

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;
    const uint   tcount = (uint)(NW * NSG);

    // RMS prologue. 64 threads reduce sum(x^2) over D, then stage
    // xs[k] = x[k]*scale*norm_w[k] into threadgroup memory for the inner dot.
    threadgroup float xs[4096];   // D<=4096 (Qwen3-4B D=2560)
    threadgroup float rsum[NSG];
    device const float * xin  = (device const float *)p3;
    device const float * nw   = (device const float *)p2;
    const uint D = (uint)ne00;
    float ss = 0.0f;
    for (uint k = (uint)tid; k < D; k += tcount) { const float v = xin[k]; ss += v * v; }
    ss = simd_sum(ss);
    if (tiisg == 0) rsum[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (short s = 0; s < NSG; ++s) tot += rsum[s];
    const float scale = rsqrt(tot / (float)D + eps);
    for (uint k = (uint)tid; k < D; k += tcount) { xs[k] = xin[k] * scale * nw[k]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // gate_w=p0, up_w=p1; normalized activation is threadgroup xs.
    device const char  * xg_base_0 = p0;
    device const char  * xu_base_0 = p1;
    threadgroup const float * y    = xs;

    const int nb = (int)ne00 / QK_K;
    const int r0 = (int)tgpig.x;
    const int first_row = (r0 * NSG + (int)sgitg) * NR0;

    device const char  * xg_base = xg_base_0 + (uint64_t)first_row * (uint64_t)nb01;
    device const char  * xu_base = xu_base_0 + (uint64_t)first_row * (uint64_t)nb01;

    const short ix = (short)(tiisg / 8);
    const short it = (short)(tiisg % 8);
    const short iq = (short)(it / 4);
    const short ir = (short)(it % 4);

    threadgroup const float * y4 = y + (int)ix * QK_K + 64 * (int)iq + 8 * (int)ir;

    float yl[16];
    float yh[16];
    float sumg[NR0] = { 0.0f, 0.0f };
    float sumu[NR0] = { 0.0f, 0.0f };

    uint16_t sc16g[4];
    uint16_t sc16u[4];
    thread const uchar * sc8g = (thread const uchar *)sc16g;
    thread const uchar * sc8u = (thread const uchar *)sc16u;

    for (int ib = (int)ix; ib < nb; ib += 4) {
        float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        device const uint16_t * scg = (device const uint16_t *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1g = (device const uint16_t *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dhg = (device const half     *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);
        device const uint16_t * scu = (device const uint16_t *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1u = (device const uint16_t *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dhu = (device const half     *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);

        for (short row = 0; row < NR0; ++row) {
            sc16g[0] = scg[0] & KMASK1;
            sc16g[1] = scg[2] & KMASK1;
            sc16g[2] = ((scg[4] >> 0) & KMASK2) | ((scg[0] & KMASK3) >> 2);
            sc16g[3] = ((scg[4] >> 4) & KMASK2) | ((scg[2] & KMASK3) >> 2);
            sc16u[0] = scu[0] & KMASK1;
            sc16u[1] = scu[2] & KMASK1;
            sc16u[2] = ((scu[4] >> 0) & KMASK2) | ((scu[0] & KMASK3) >> 2);
            sc16u[3] = ((scu[4] >> 4) & KMASK2) | ((scu[2] & KMASK3) >> 2);

            device const uint16_t * q2g = q1g + 32;
            device const uint16_t * q2u = q1u + 32;

            float4 accg1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accg2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accu1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accu2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (short i = 0; i < 4; ++i) {
                accg1[0] += yl[2 * i + 0] * (float)(q1g[i] & 0x000F);
                accg1[1] += yl[2 * i + 1] * (float)(q1g[i] & 0x0F00);
                accg1[2] += yl[2 * i + 8] * (float)(q1g[i] & 0x00F0);
                accg1[3] += yl[2 * i + 9] * (float)(q1g[i] & 0xF000);
                accg2[0] += yh[2 * i + 0] * (float)(q2g[i] & 0x000F);
                accg2[1] += yh[2 * i + 1] * (float)(q2g[i] & 0x0F00);
                accg2[2] += yh[2 * i + 8] * (float)(q2g[i] & 0x00F0);
                accg2[3] += yh[2 * i + 9] * (float)(q2g[i] & 0xF000);
                accu1[0] += yl[2 * i + 0] * (float)(q1u[i] & 0x000F);
                accu1[1] += yl[2 * i + 1] * (float)(q1u[i] & 0x0F00);
                accu1[2] += yl[2 * i + 8] * (float)(q1u[i] & 0x00F0);
                accu1[3] += yl[2 * i + 9] * (float)(q1u[i] & 0xF000);
                accu2[0] += yh[2 * i + 0] * (float)(q2u[i] & 0x000F);
                accu2[1] += yh[2 * i + 1] * (float)(q2u[i] & 0x0F00);
                accu2[2] += yh[2 * i + 8] * (float)(q2u[i] & 0x00F0);
                accu2[3] += yh[2 * i + 9] * (float)(q2u[i] & 0xF000);
            }

            sumg[row] += (float)dhg[0] * ((accg1[0] + (1.0f/256.0f) * accg1[1]) * (float)sc8g[0] +
                                          (accg1[2] + (1.0f/256.0f) * accg1[3]) * (float)sc8g[1] * (1.0f/16.0f) +
                                          (accg2[0] + (1.0f/256.0f) * accg2[1]) * (float)sc8g[4] +
                                          (accg2[2] + (1.0f/256.0f) * accg2[3]) * (float)sc8g[5] * (1.0f/16.0f)) -
                         (float)dhg[1] * ((float)sumy[0] * (float)sc8g[2] + (float)sumy[1] * (float)sc8g[3] +
                                          (float)sumy[2] * (float)sc8g[6] + (float)sumy[3] * (float)sc8g[7]);
            sumu[row] += (float)dhu[0] * ((accu1[0] + (1.0f/256.0f) * accu1[1]) * (float)sc8u[0] +
                                          (accu1[2] + (1.0f/256.0f) * accu1[3]) * (float)sc8u[1] * (1.0f/16.0f) +
                                          (accu2[0] + (1.0f/256.0f) * accu2[1]) * (float)sc8u[4] +
                                          (accu2[2] + (1.0f/256.0f) * accu2[3]) * (float)sc8u[5] * (1.0f/16.0f)) -
                         (float)dhu[1] * ((float)sumy[0] * (float)sc8u[2] + (float)sumy[1] * (float)sc8u[3] +
                                          (float)sumy[2] * (float)sc8u[6] + (float)sumy[3] * (float)sc8u[7]);

            q1g = (device const uint16_t *)((device const char *)q1g + (uint)nb01);
            scg = (device const uint16_t *)((device const char *)scg + (uint)nb01);
            dhg = (device const half     *)((device const char *)dhg + (uint)nb01);
            q1u = (device const uint16_t *)((device const char *)q1u + (uint)nb01);
            scu = (device const uint16_t *)((device const char *)scu + (uint)nb01);
            dhu = (device const half     *)((device const char *)dhu + (uint)nb01);
        }

        y4 += 4 * QK_K;
    }

    // Dense SwiGLU finalize: consume gate/up in register, write only dst_mid (p4).
    device float * dst_mid_f32 = (device float *)p4;
    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {
            const int out_row = first_row + (int)row;
            const float g = sum_gate;
            const float u = sum_up;
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32[out_row] = silu * u;
        }
    }
    (void)tid;
}
"###;
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("rms_gate_up_swiglu_q4k compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_mul_mv_rms_gate_up_swiglu_q4_K_f32", None)
            .map_err(|e| anyhow::anyhow!("rms_gate_up_swiglu_q4k lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("rms_gate_up_swiglu_q4k pipeline failed: {}", e))?;
        let _ = self.glm_rms_gate_up_swiglu_q4k_pipeline.set(pso);
        Ok(self.glm_rms_gate_up_swiglu_q4k_pipeline.get().unwrap())
    }

    /// F1 dense gate/up+SwiGLU fused Q4_K matvec (emitted by mlir_to_msl,
    /// MulMvGateUpSwigluQ4KF32). p0=gate_w, p1=up_w, p2=x, p3=dst_mid;
    /// uniforms ne00(=D), ne0(=INTER), nb01(=q4_K row stride). NSG=2,NR0=2.
    pub(crate) fn ensure_glm_gate_up_swiglu_q4k_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_gate_up_swiglu_q4k_pipeline.get() {
            return Ok(p);
        }
        let src = r###"#include <metal_stdlib>
using namespace metal;
kernel void ds4_kernel_mul_mv_gate_up_swiglu_q4_K_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device  char* p3 [[ buffer(3) ]],
    constant uint&  ne00            [[ buffer(4) ]],
    constant uint&  ne0             [[ buffer(5) ]],
    constant uint&  nb01            [[ buffer(6) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{

    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 2;          // N_R0_Q4_K
    constexpr int   QK_K = 256;
    constexpr uint  Q4K_BLOCK_BYTES = 144u;
    constexpr uint16_t KMASK1 = 0x3f3f;
    constexpr uint16_t KMASK2 = 0x0f0f;
    constexpr uint16_t KMASK3 = 0xc0c0;

    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;

    // Dense: no ids/token demux. gate_w=p0, up_w=p1, x=p2 (contiguous [D]).
    device const char  * xg_base_0 = p0;
    device const char  * xu_base_0 = p1;
    device const float * y         = (device const float *)p2;

    const int nb = (int)ne00 / QK_K;
    const int r0 = (int)tgpig.x;
    const int first_row = (r0 * NSG + (int)sgitg) * NR0;

    device const char  * xg_base = xg_base_0 + (uint64_t)first_row * (uint64_t)nb01;
    device const char  * xu_base = xu_base_0 + (uint64_t)first_row * (uint64_t)nb01;

    const short ix = (short)(tiisg / 8);
    const short it = (short)(tiisg % 8);
    const short iq = (short)(it / 4);
    const short ir = (short)(it % 4);

    device const float * y4 = y + (int)ix * QK_K + 64 * (int)iq + 8 * (int)ir;

    float yl[16];
    float yh[16];
    float sumg[NR0] = { 0.0f, 0.0f };
    float sumu[NR0] = { 0.0f, 0.0f };

    uint16_t sc16g[4];
    uint16_t sc16u[4];
    thread const uchar * sc8g = (thread const uchar *)sc16g;
    thread const uchar * sc8u = (thread const uchar *)sc16u;

    for (int ib = (int)ix; ib < nb; ib += 4) {
        float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        device const uint16_t * scg = (device const uint16_t *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1g = (device const uint16_t *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dhg = (device const half     *)(xg_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);
        device const uint16_t * scu = (device const uint16_t *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES +  4u) + (uint)iq;
        device const uint16_t * q1u = (device const uint16_t *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const half     * dhu = (device const half     *)(xu_base + (uint)ib * Q4K_BLOCK_BYTES +  0u);

        for (short row = 0; row < NR0; ++row) {
            sc16g[0] = scg[0] & KMASK1;
            sc16g[1] = scg[2] & KMASK1;
            sc16g[2] = ((scg[4] >> 0) & KMASK2) | ((scg[0] & KMASK3) >> 2);
            sc16g[3] = ((scg[4] >> 4) & KMASK2) | ((scg[2] & KMASK3) >> 2);
            sc16u[0] = scu[0] & KMASK1;
            sc16u[1] = scu[2] & KMASK1;
            sc16u[2] = ((scu[4] >> 0) & KMASK2) | ((scu[0] & KMASK3) >> 2);
            sc16u[3] = ((scu[4] >> 4) & KMASK2) | ((scu[2] & KMASK3) >> 2);

            device const uint16_t * q2g = q1g + 32;
            device const uint16_t * q2u = q1u + 32;

            float4 accg1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accg2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accu1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 accu2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (short i = 0; i < 4; ++i) {
                accg1[0] += yl[2 * i + 0] * (float)(q1g[i] & 0x000F);
                accg1[1] += yl[2 * i + 1] * (float)(q1g[i] & 0x0F00);
                accg1[2] += yl[2 * i + 8] * (float)(q1g[i] & 0x00F0);
                accg1[3] += yl[2 * i + 9] * (float)(q1g[i] & 0xF000);
                accg2[0] += yh[2 * i + 0] * (float)(q2g[i] & 0x000F);
                accg2[1] += yh[2 * i + 1] * (float)(q2g[i] & 0x0F00);
                accg2[2] += yh[2 * i + 8] * (float)(q2g[i] & 0x00F0);
                accg2[3] += yh[2 * i + 9] * (float)(q2g[i] & 0xF000);
                accu1[0] += yl[2 * i + 0] * (float)(q1u[i] & 0x000F);
                accu1[1] += yl[2 * i + 1] * (float)(q1u[i] & 0x0F00);
                accu1[2] += yl[2 * i + 8] * (float)(q1u[i] & 0x00F0);
                accu1[3] += yl[2 * i + 9] * (float)(q1u[i] & 0xF000);
                accu2[0] += yh[2 * i + 0] * (float)(q2u[i] & 0x000F);
                accu2[1] += yh[2 * i + 1] * (float)(q2u[i] & 0x0F00);
                accu2[2] += yh[2 * i + 8] * (float)(q2u[i] & 0x00F0);
                accu2[3] += yh[2 * i + 9] * (float)(q2u[i] & 0xF000);
            }

            sumg[row] += (float)dhg[0] * ((accg1[0] + (1.0f/256.0f) * accg1[1]) * (float)sc8g[0] +
                                          (accg1[2] + (1.0f/256.0f) * accg1[3]) * (float)sc8g[1] * (1.0f/16.0f) +
                                          (accg2[0] + (1.0f/256.0f) * accg2[1]) * (float)sc8g[4] +
                                          (accg2[2] + (1.0f/256.0f) * accg2[3]) * (float)sc8g[5] * (1.0f/16.0f)) -
                         (float)dhg[1] * ((float)sumy[0] * (float)sc8g[2] + (float)sumy[1] * (float)sc8g[3] +
                                          (float)sumy[2] * (float)sc8g[6] + (float)sumy[3] * (float)sc8g[7]);
            sumu[row] += (float)dhu[0] * ((accu1[0] + (1.0f/256.0f) * accu1[1]) * (float)sc8u[0] +
                                          (accu1[2] + (1.0f/256.0f) * accu1[3]) * (float)sc8u[1] * (1.0f/16.0f) +
                                          (accu2[0] + (1.0f/256.0f) * accu2[1]) * (float)sc8u[4] +
                                          (accu2[2] + (1.0f/256.0f) * accu2[3]) * (float)sc8u[5] * (1.0f/16.0f)) -
                         (float)dhu[1] * ((float)sumy[0] * (float)sc8u[2] + (float)sumy[1] * (float)sc8u[3] +
                                          (float)sumy[2] * (float)sc8u[6] + (float)sumy[3] * (float)sc8u[7]);

            q1g = (device const uint16_t *)((device const char *)q1g + (uint)nb01);
            scg = (device const uint16_t *)((device const char *)scg + (uint)nb01);
            dhg = (device const half     *)((device const char *)dhg + (uint)nb01);
            q1u = (device const uint16_t *)((device const char *)q1u + (uint)nb01);
            scu = (device const uint16_t *)((device const char *)scu + (uint)nb01);
            dhu = (device const half     *)((device const char *)dhu + (uint)nb01);
        }

        y4 += 4 * QK_K;
    }

    // Dense SwiGLU finalize: consume gate/up in register, write only dst_mid.
    device float * dst_mid_f32 = (device float *)p3;
    for (short row = 0; row < NR0 && first_row + (int)row < (int)ne0; ++row) {
        const float sum_gate = simd_sum(sumg[row]);
        const float sum_up   = simd_sum(sumu[row]);
        if (tiisg == 0) {
            const int out_row = first_row + (int)row;
            const float g = sum_gate;
            const float u = sum_up;
            const float silu = g / (1.0f + exp(-g));
            dst_mid_f32[out_row] = silu * u;
        }
    }
    (void)tid;
}
"###;
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("gate_up_swiglu_q4k compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_mul_mv_gate_up_swiglu_q4_K_f32", None)
            .map_err(|e| anyhow::anyhow!("gate_up_swiglu_q4k lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("gate_up_swiglu_q4k pipeline build failed: {}", e))?;
        let _ = self.glm_gate_up_swiglu_q4k_pipeline.set(pso);
        Ok(self.glm_gate_up_swiglu_q4k_pipeline.get().unwrap())
    }

    /// Dense vectorized Q4_K matvec — the FFN parity kernel, EMITTED BY mlir_to_msl
    /// (KernelType::MulMvQ4KF32). Byte-identical to `convert_mlir_to_msl` output for
    /// `__tile_mul_mv_q4_K_f32`. llama.cpp mul_mv_q4_K shape: float4 acc, yl/yh split,
    /// uint16 nibble unpack, sc16 6-bit scale unpack; NSG=2 NR0=2. p0=w p1=x p2=dst.
    /// Uniforms: ne00=d_in (buf 4), ne01=d_out (buf 5), nb01=q4_K row stride (buf 11);
    /// the unused shell uniforms (6-10,12-14) are bound to a scratch zero.
    pub(crate) fn ensure_glm_matvec_q4_k_gen_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q4_k_gen_pipeline.get() {
            return Ok(p);
        }
        let src = r###"#include <metal_stdlib>
using namespace metal;

kernel void ds4_kernel_mul_mv_q4_K_f32(
    device const  char* p0 [[ buffer(0) ]],
    device const  char* p1 [[ buffer(1) ]],
    device const  char* p2 [[ buffer(2) ]],
    device  char* p3 [[ buffer(3) ]],
    constant uint&  ne00   [[ buffer(4) ]],
    constant uint&  ne01   [[ buffer(5) ]],
    constant uint&  ne0    [[ buffer(6) ]],
    constant uint&  ne1    [[ buffer(7) ]],
    constant uint&  ne11   [[ buffer(8) ]],
    constant uint&  nei0   [[ buffer(9) ]],
    constant uint&  nbi1   [[ buffer(10) ]],
    constant uint&  nb01   [[ buffer(11) ]],
    constant uint&  nb02   [[ buffer(12) ]],
    constant uint&  nb11   [[ buffer(13) ]],
    constant uint&  nb12   [[ buffer(14) ]],
    uint3 tgpig    [[ threadgroup_position_in_grid ]],
    uint tid       [[ thread_index_in_threadgroup ]],
    uint simd_lane [[ thread_index_in_simdgroup ]],
    uint simd_id   [[ simdgroup_index_in_threadgroup ]]
)
{

    constexpr short NW   = 32;
    constexpr short NSG  = 2;
    constexpr short NR0  = 2;          // N_R0_Q4_K
    constexpr int   QK_K = 256;
    constexpr uint  Q4K_BLOCK_BYTES = 144u;
    constexpr uint16_t KMASK1 = 0x3f3f;
    constexpr uint16_t KMASK2 = 0x0f0f;
    constexpr uint16_t KMASK3 = 0xc0c0;
    const ushort tiisg = (ushort)simd_lane;
    const ushort sgitg = (ushort)simd_id;
    const int nb = (int)ne00 / QK_K;
    const uint r0 = (tgpig.x * (uint)NSG + (uint)sgitg) * (uint)NR0;
    const uint ix = (uint)(tiisg / 8);
    const uint it = (uint)(tiisg % 8);
    const uint iq = it / 4;
    const uint ir = it % 4;
    device const float * y4 = (device const float *)p1 + (ix * QK_K);
    float yl[16];
    float yh[16];
    float sumf[NR0] = { 0.0f, 0.0f };
    uint16_t sc16[4];
    thread const uchar * sc8 = (thread const uchar *)sc16;
    device const char * x_base = p0 + (uint)r0 * nb01;
    for (int ib = (int)ix; ib < nb; ib += 4) {
        float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        device const uint16_t * q1 = (device const uint16_t *)(x_base + (uint)ib * Q4K_BLOCK_BYTES + 16u) + (uint)(16 * iq + 4 * ir);
        device const uint16_t * scb = (device const uint16_t *)(x_base + (uint)ib * Q4K_BLOCK_BYTES + 4u) + ir;
        device const half     * dhb = (device const half *)(x_base + (uint)ib * Q4K_BLOCK_BYTES);
        for (short row = 0; row < NR0; ++row) {
            sc16[0] = scb[0] & KMASK1;
            sc16[1] = scb[2] & KMASK1;
            sc16[2] = ((scb[4] >> 0) & KMASK2) | ((scb[0] & KMASK3) >> 2);
            sc16[3] = ((scb[4] >> 4) & KMASK2) | ((scb[2] & KMASK3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 acc2 = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (float)(q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (float)(q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (float)(q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (float)(q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (float)(q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (float)(q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (float)(q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (float)(q2[i] & 0xF000);
            }
            sumf[row] += (float)dhb[0] * ((acc1[0] + (1.0f/256.0f) * acc1[1]) * (float)sc8[0] +
                                          (acc1[2] + (1.0f/256.0f) * acc1[3]) * (float)sc8[1] * (1.0f/16.0f) +
                                          (acc2[0] + (1.0f/256.0f) * acc2[1]) * (float)sc8[4] +
                                          (acc2[2] + (1.0f/256.0f) * acc2[3]) * (float)sc8[5] * (1.0f/16.0f)) -
                         (float)dhb[1] * ((float)sumy[0] * (float)sc8[2] + (float)sumy[1] * (float)sc8[3] +
                                          (float)sumy[2] * (float)sc8[6] + (float)sumy[3] * (float)sc8[7]);
            q1  = (device const uint16_t *)((device const char *)q1  + (uint)nb01);
            scb = (device const uint16_t *)((device const char *)scb + (uint)nb01);
            dhb = (device const half     *)((device const char *)dhb + (uint)nb01);
        }
        y4 += 4 * QK_K;
    }
    device float * dst_f32 = (device float *)p2;
    for (short row = 0; row < NR0; ++row) {
        const float r = simd_sum(sumf[row]);
        if (tiisg == 0 && (r0 + (uint)row) < (uint)ne01) {
            dst_f32[r0 + (uint)row] = r;
        }
    }
}


"###;
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_gen compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_mul_mv_q4_K_f32", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_gen lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_gen pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q4_k_gen_pipeline.set(pso);
        Ok(self.glm_matvec_q4_k_gen_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matvec_q4_k_r_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q4_k_r_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define NSG 2\n\
#define N_R0 4\n\
kernel void ds4_kernel_glm_matvec_q4_k_r(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        device const float *bias  [[buffer(5)]],\n\
        constant uint      &flags [[buffer(6)]],\n\
        uint3  tgpig[[threadgroup_position_in_grid]],\n\
        ushort tiisg[[thread_index_in_simdgroup]],\n\
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {\n\
    const uint n_blk = d_in / 256u;\n\
    const uint nb32  = n_blk * 8u;\n\
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * N_R0;\n\
    float yl[32];\n\
    float sumf[N_R0] = {0.f};\n\
    const uint ix = tiisg;\n\
    for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {\n\
        const uint b    = ib32 >> 3;\n\
        const uint isb  = ib32 & 7u;\n\
        const uint base = b * 256u + isb * 32u;\n\
        for (short i = 0; i < 32; i++) yl[i] = x[base + i];\n\
        const uint hi   = isb & 1u;\n\
        const uint qoff = (isb / 2u) * 32u;\n\
        for (short row = 0; row < N_R0; row++) {\n\
            if (first_row + row >= (int)d_out) break;\n\
            device const uchar *blk = w + (ulong)(first_row + row) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
            const float d    = (float)as_type<half>((ushort)((ushort)blk[0] | ((ushort)blk[1] << 8)));\n\
            const float dmin = (float)as_type<half>((ushort)((ushort)blk[2] | ((ushort)blk[3] << 8)));\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            const float dl = d * (float)sc;\n\
            const float ml = dmin * (float)mn;\n\
            device const ushort *qv = (device const ushort *)(qs + qoff);\n\
            float4 sacc = {0.f,0.f,0.f,0.f};\n\
            float sumyl = 0.f;\n\
            if (hi == 0u) {\n\
                for (short j = 0; j < 16; j++) {\n\
                    ushort w2 = qv[j];\n\
                    sacc[0] += (float)(w2 & 0x000Fu) * yl[2*j+0];\n\
                    sacc[1] += (float)((w2 >> 8) & 0x000Fu) * yl[2*j+1];\n\
                    sumyl += yl[2*j+0] + yl[2*j+1];\n\
                }\n\
            } else {\n\
                for (short j = 0; j < 16; j++) {\n\
                    ushort w2 = qv[j];\n\
                    sacc[0] += (float)((w2 >> 4) & 0x000Fu) * yl[2*j+0];\n\
                    sacc[1] += (float)((w2 >> 12) & 0x000Fu) * yl[2*j+1];\n\
                    sumyl += yl[2*j+0] + yl[2*j+1];\n\
                }\n\
            }\n\
            sumf[row] += dl * (sacc[0] + sacc[1]) - ml * sumyl;\n\
        }\n\
    }\n\
    for (int row = 0; row < N_R0 && first_row + row < (int)d_out; row++) {\n\
        const float r = simd_sum(sumf[row]);\n\
        if (tiisg == 0) {\n\
            float v = r;\n\
            if ((flags & 1u) != 0u) v += bias[first_row + row];\n\
            out[first_row + row] = ((flags & 2u) != 0u) ? (out[first_row + row] + v) : v;\n\
        }\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_r compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q4_k_r", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_r lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q4_k_r pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q4_k_r_pipeline.set(pso);
        Ok(self.glm_matvec_q4_k_r_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matvec_q6_k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_q6_k_pipeline.get() {
            return Ok(p);
        }
        // block_q6_K (210 B / 256 w): ql[128] qh[64] scales[16](i8) d(half). Two
        // 128-wide halves; per l<32 unpack 4 weights (q1..q4) from ql nibbles + qh
        // 2-bit, scaled by sc[is{,+2,+4,+6}], minus 32.
        //
        // Field byte offsets are DERIVED from q6k_layout (mirrors
        // tile_kernel_builder::quant::BlockQ6K, kept in sync by q6k_layout_matches_typed
        // in tests) rather than hand-typed — the F2 guard: ql/qh/scales/d offsets and the
        // 210-byte stride can no longer drift from the canonical block layout. The compute
        // body (the ql-nibble + qh-2bit weight reconstruction) stays a static string.
        mod q6k_layout {
            pub const BLOCK_BYTES: usize = 210;
            pub const OFF_QH: usize = 128;
            pub const OFF_SCALES: usize = 192;
            pub const OFF_D: usize = 208; // half at the END
            const _: () = assert!(OFF_QH == 128 && OFF_SCALES == OFF_QH + 64);
            const _: () = assert!(OFF_D == OFF_SCALES + 16 && OFF_D + 2 == BLOCK_BYTES);
        }
        use q6k_layout as L;
        let src = format!(
            "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_q6_k(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        uint  row [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {{\n\
    if (row >= d_out) return;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + (ulong)row * (ulong)n_blk * {bb}ul;\n\
    float acc = 0.0f;\n\
    for (uint b = lid; b < n_blk; b += tcnt) {{\n\
        device const uchar *blk = wr + (ulong)b * {bb}ul;\n\
        device const uchar *ql = blk;\n\
        device const uchar *qh = blk + {off_qh};\n\
        device const uchar *scales = blk + {off_scales};\n\
        ushort db = (ushort)blk[{off_d}] | ((ushort)blk[{off_d1}] << 8);\n\
        float d = (float)as_type<half>(db);\n\
        uint kbase = b * 256u;\n\
        for (uint n = 0u; n < 256u; n += 128u) {{\n\
            device const uchar *ql_h = ql + n / 2u;\n\
            device const uchar *qh_h = qh + n / 4u;\n\
            device const uchar *sc = scales + n / 16u;\n\
            for (uint l = 0u; l < 32u; l++) {{\n\
                uint is = l / 16u;\n\
                int q1 = (int)(ql_h[l] & 0xFu) | ((int)(qh_h[l] & 3u) << 4);\n\
                int q2 = (int)(ql_h[l + 32u] & 0xFu) | ((int)((qh_h[l] >> 2) & 3u) << 4);\n\
                int q3 = (int)(ql_h[l] >> 4) | ((int)((qh_h[l] >> 4) & 3u) << 4);\n\
                int q4 = (int)(ql_h[l + 32u] >> 4) | ((int)((qh_h[l] >> 6) & 3u) << 4);\n\
                uint p = kbase + n + l;\n\
                acc += d * (float)(char)sc[is]      * (float)(q1 - 32) * x[p];\n\
                acc += d * (float)(char)sc[is + 2u] * (float)(q2 - 32) * x[p + 32u];\n\
                acc += d * (float)(char)sc[is + 4u] * (float)(q3 - 32) * x[p + 64u];\n\
                acc += d * (float)(char)sc[is + 6u] * (float)(q4 - 32) * x[p + 96u];\n\
            }}\n\
        }}\n\
    }}\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {{\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }}\n\
    if (lid == 0u) out[row] = scratch[0];\n\
}}\n",
            bb = L::BLOCK_BYTES,
            off_qh = L::OFF_QH,
            off_scales = L::OFF_SCALES,
            off_d = L::OFF_D,
            off_d1 = L::OFF_D + 1,
        );
        let src = src.as_str();
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q6_k compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_q6_k", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q6_k lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_q6_k pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_q6_k_pipeline.set(pso);
        Ok(self.glm_matvec_q6_k_pipeline.get().unwrap())
    }

    /// Compile a batched K-quant matmul kernel: the common 2D-grid skeleton (flattened
    /// 1D, tcnt-strided blocks + tree reduce, byte-identical to the matvec) wrapped
    /// around `body` — the per-block dequant+accumulate (reads `blk`/`kbase`/`xr`,
    /// adds into `acc`), lifted verbatim from the matching `glm_matvec_*` inner loop.
    fn compile_glm_matmul(
        &self,
        name: &str,
        wpb: usize,
        bpb: usize,
        body: &str,
    ) -> Result<metal::ComputePipelineState> {
        let src = String::new()
            + "#include <metal_stdlib>\nusing namespace metal;\n"
            + "kernel void "
            + name
            + "(\n"
            + "device const uchar *w [[buffer(0)]],\n"
            + "device const float *x [[buffer(1)]],\n"
            + "device float *out [[buffer(2)]],\n"
            + "constant uint &d_in [[buffer(3)]],\n"
            + "constant uint &d_out [[buffer(4)]],\n"
            + "constant uint &rows [[buffer(5)]],\n"
            + "uint gid [[threadgroup_position_in_grid]],\n"
            + "uint lid [[thread_position_in_threadgroup]],\n"
            + "uint tcnt [[threads_per_threadgroup]]) {\n"
            + "if (gid >= rows * d_out) return;\n"
            + "uint orow = gid % d_out;\n"
            + "uint brow = gid / d_out;\n"
            + &format!("uint n_blk = d_in / {wpb}u;\n")
            + &format!("device const uchar *wr = w + (ulong)orow * (ulong)n_blk * {bpb}ul;\n")
            + "device const float *xr = x + (ulong)brow * (ulong)d_in;\n"
            + "float acc = 0.0f;\n"
            + "for (uint b = lid; b < n_blk; b += tcnt) {\n"
            + &format!("device const uchar *blk = wr + (ulong)b * {bpb}ul;\n")
            + &format!("uint kbase = b * {wpb}u;\n")
            + body
            + "\n"
            + "}\n"
            + "threadgroup float scratch[256];\n"
            + "scratch[lid] = acc;\n"
            + "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            + "for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n"
            + "if (lid < s) scratch[lid] += scratch[lid + s];\n"
            + "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            + "}\n"
            + "if (lid == 0u) out[(ulong)brow * d_out + orow] = scratch[0];\n"
            + "}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("{name} compile failed: {}", e))?;
        let func = lib
            .get_function(name, None)
            .map_err(|e| anyhow::anyhow!("{name} lookup failed: {}", e))?;
        self.device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("{name} pipeline build failed: {}", e))
    }

    pub(crate) fn ensure_glm_matmul_q5_k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q5_k_pipeline.get() {
            return Ok(p);
        }
        let body = "\
ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
float d = (float)as_type<half>(db);\n\
float dmin = (float)as_type<half>(mb);\n\
device const uchar *scales = blk + 4;\n\
device const uchar *qh = blk + 16;\n\
device const uchar *qs = blk + 48;\n\
for (uint isb = 0u; isb < 8u; isb++) {\n\
    uchar sc, mn;\n\
    if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
    else {\n\
        sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
        mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
    }\n\
    float dl = d * (float)sc;\n\
    float ml = dmin * (float)mn;\n\
    device const uchar *q = qs + (isb / 2u) * 32u;\n\
    uint hi = isb & 1u;\n\
    uint base = kbase + isb * 32u;\n\
    for (uint k = 0u; k < 32u; k++) {\n\
        uint nib = (hi == 0u) ? (uint)(q[k] & 0xFu) : (uint)(q[k] >> 4);\n\
        uint h = ((uint)qh[k] >> isb) & 1u;\n\
        float wv = dl * (float)(nib + (h << 4)) - ml;\n\
        acc += wv * xr[base + k];\n\
    }\n\
}";
        let pso = self.compile_glm_matmul("ds4_kernel_glm_matmul_q5_k", 256, 176, body)?;
        let _ = self.glm_matmul_q5_k_pipeline.set(pso);
        Ok(self.glm_matmul_q5_k_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matmul_q4_k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_pipeline.get() {
            return Ok(p);
        }
        let body = "\
ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
float d = (float)as_type<half>(db);\n\
float dmin = (float)as_type<half>(mb);\n\
device const uchar *scales = blk + 4;\n\
device const uchar *qs = blk + 16;\n\
for (uint isb = 0u; isb < 8u; isb++) {\n\
    uchar sc, mn;\n\
    if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
    else {\n\
        sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
        mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
    }\n\
    float dl = d * (float)sc;\n\
    float ml = dmin * (float)mn;\n\
    device const uchar *q = qs + (isb / 2u) * 32u;\n\
    uint hi = isb & 1u;\n\
    uint base = kbase + isb * 32u;\n\
    for (uint k = 0u; k < 32u; k++) {\n\
        uint nib = (hi == 0u) ? (uint)(q[k] & 0xFu) : (uint)(q[k] >> 4);\n\
        float wv = dl * (float)nib - ml;\n\
        acc += wv * xr[base + k];\n\
    }\n\
}";
        let pso = self.compile_glm_matmul("ds4_kernel_glm_matmul_q4_k", 256, 144, body)?;
        let _ = self.glm_matmul_q4_k_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_pipeline.get().unwrap())
    }

    /// Qwen-parity lever B: Q4_K tiled GEMM `out[M,N] = X[M,K] @ Wᵀ` using the M-series
    /// matrix units (`simdgroup_float8x8` MMA). One simdgroup (32 threads) per 8×8 output
    /// tile: it dequants each 256-weight Q4_K block of its 8 weight rows into threadgroup
    /// memory ONCE (vs the batched-matvec re-reading the weight per row), then accumulates
    /// with `simdgroup_multiply_accumulate` over K. Requires M%8==0, d_out%8==0, d_in%256==0
    /// (caller falls back otherwise). Same f32 result as the matvec (argmax-identical;
    /// accumulation order differs). This is the `mul_mm` equivalent for prefill.
    pub(crate) fn ensure_glm_matmul_q4_k_mma_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mma_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q4_k_mma(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 8u;\n\
    const uint m0 = tgpig.y * 8u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup float wsh[8 * 256];\n\
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint pp = 0u; pp < 2u; pp++) {\n\
            uint pi = tiisg + pp * 32u;\n\
            uint r = pi >> 3;\n\
            uint isb = pi & 7u;\n\
            device const uchar *blk = w + (ulong)(n0 + r) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float dd = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(mb);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            float dl = dd * (float)sc;\n\
            float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            uint hi = isb & 1u;\n\
            for (uint kk = 0u; kk < 32u; kk++) {\n\
                uint nib = (hi == 0u) ? (uint)(q[kk] & 0xFu) : (uint)(q[kk] >> 4);\n\
                wsh[r * 256u + isb * 32u + kk] = dl * (float)nib - ml;\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint kk = 0u; kk < 256u; kk += 8u) {\n\
            simdgroup_float8x8 A, B;\n\
            simdgroup_load(A, x + (ulong)m0 * (ulong)d_in + (ulong)b * 256ul + (ulong)kk, (ulong)d_in);\n\
            simdgroup_load(B, wsh + kk, 256, ulong2(0, 0), true);\n\
            simdgroup_multiply_accumulate(acc, A, B, acc);\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    simdgroup_store(acc, out + (ulong)m0 * (ulong)d_out + (ulong)n0, (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mma", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mma_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mma_pipeline.get().unwrap())
    }

    /// Lever B widened to 64×64 tiles (llama.cpp `mul_mm` tiling): a 128-thread threadgroup
    /// (4 simdgroups in a 2×2 layout) computes a 64×64 output tile; each simdgroup owns a
    /// 32×32 sub-region as a 4×4 register-blocked array of `simdgroup_float8x8` accumulators.
    /// Each Q4_K sub-block is dequanted into 8 KB of threadgroup memory ONCE per K-step and
    /// every loaded A/B 8×8 tile is reused across the 4×4 accumulator grid (4× activation +
    /// 4× weight reuse vs the 8×8 kernel). Requires rows%64==0, d_out%64==0, d_in%256==0.
    ///
    /// ⚠ MEASURED SLOWER than the 8×8 kernel here (4B prefill ~38 vs ~65 tok/s), coherent
    /// (0/8) — the 16 f32 accumulators/simdgroup + 8 A/B tiles spill registers. To beat 8×8
    /// this needs the llama.cpp tuning: HALF-precision A/B (halves register + bandwidth),
    /// fewer accumulators per simdgroup, and double-buffered shared loads. Opt-in DS4_QWEN_MMA=64.
    /// The winning idea (half-precision A/B) is realised in the 32×32 mma32h kernel, which the
    /// default (DS4_QWEN_MMA=1) now selects where the 32-tile divides.
    pub(crate) fn ensure_glm_matmul_q4_k_mma64_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mma64_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q4_k_mma64(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tiisg [[thread_index_in_simdgroup]],\n\
        uint   sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    const uint n0 = tgpig.x * 64u;\n\
    const uint m0 = tgpig.y * 64u;\n\
    const uint n_blk = d_in / 256u;\n\
    const uint sgr = sgitg >> 1;\n\
    const uint sgc = sgitg & 1u;\n\
    const uint tid = sgitg * 32u + tiisg;\n\
    threadgroup float wsh[64 * 32];\n\
    simdgroup_float8x8 acc[4][4];\n\
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            if (tid < 64u) {\n\
                uint row = tid;\n\
                device const uchar *blk = w + (ulong)(n0 + row) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
                ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
                ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
                float dd = (float)as_type<half>(db);\n\
                float dmin = (float)as_type<half>(mb);\n\
                device const uchar *scales = blk + 4;\n\
                device const uchar *qs = blk + 16;\n\
                uchar sc, mn;\n\
                if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
                else {\n\
                    sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                    mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
                }\n\
                float dl = dd * (float)sc;\n\
                float ml = dmin * (float)mn;\n\
                device const uchar *q = qs + (isb / 2u) * 32u;\n\
                uint hi = isb & 1u;\n\
                for (uint kk = 0u; kk < 32u; kk++) {\n\
                    uint nib = (hi == 0u) ? (uint)(q[kk] & 0xFu) : (uint)(q[kk] >> 4);\n\
                    wsh[row * 32u + kk] = dl * (float)nib - ml;\n\
                }\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
            const uint gk = b * 256u + isb * 32u;\n\
            for (uint kk = 0u; kk < 32u; kk += 8u) {\n\
                simdgroup_float8x8 A[4], B[4];\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    simdgroup_load(A[ci], x + (ulong)(m0 + sgr * 32u + ci * 8u) * (ulong)d_in + (ulong)gk + (ulong)kk, (ulong)d_in);\n\
                for (uint cj = 0u; cj < 4u; cj++)\n\
                    simdgroup_load(B[cj], wsh + (sgc * 32u + cj * 8u) * 32u + kk, 32, ulong2(0, 0), true);\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    for (uint cj = 0u; cj < 4u; cj++)\n\
                        simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
    }\n\
    for (uint ci = 0u; ci < 4u; ci++)\n\
        for (uint cj = 0u; cj < 4u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(m0 + sgr * 32u + ci * 8u) * (ulong)d_out + (ulong)(n0 + sgc * 32u + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma64 compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mma64", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma64 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma64 pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mma64_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mma64_pipeline.get().unwrap())
    }

    /// Lever B, 16×16 output tile per threadgroup: ONE simdgroup (32 threads) owns the whole
    /// tile as a 2×2 array of `simdgroup_float8x8` accumulators (4 accumulators — a quarter of
    /// the 64×64 kernel's per-simdgroup pressure). Each K-block dequants 16 weight rows into
    /// threadgroup memory once, then every loaded A/B 8×8 tile is reused across the 2×2 grid
    /// (2× activation + 2× weight reuse vs the 8×8 kernel), with far lower register pressure
    /// than the 64×64 tiling. Activations load straight from device f32. Requires rows%16==0,
    /// d_out%16==0, d_in%256==0. Same f32 accumulation as the 8×8 kernel (argmax-identical).
    pub(crate) fn ensure_glm_matmul_q4_k_mma16_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mma16_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q4_k_mma16(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 16u;\n\
    const uint m0 = tgpig.y * 16u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup float wsh[16 * 256];\n\
    simdgroup_float8x8 acc[2][2];\n\
    for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 2u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint pp = 0u; pp < 4u; pp++) {\n\
            uint pi = tiisg + pp * 32u;\n\
            uint r = pi >> 3;\n\
            uint isb = pi & 7u;\n\
            device const uchar *blk = w + (ulong)(n0 + r) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float dd = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(mb);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            float dl = dd * (float)sc;\n\
            float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            uint hi = isb & 1u;\n\
            for (uint kk = 0u; kk < 32u; kk++) {\n\
                uint nib = (hi == 0u) ? (uint)(q[kk] & 0xFu) : (uint)(q[kk] >> 4);\n\
                wsh[r * 256u + isb * 32u + kk] = dl * (float)nib - ml;\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint kk = 0u; kk < 256u; kk += 8u) {\n\
            simdgroup_float8x8 A[2], B[2];\n\
            for (uint ci = 0u; ci < 2u; ci++)\n\
                simdgroup_load(A[ci], x + (ulong)(m0 + ci * 8u) * (ulong)d_in + (ulong)b * 256ul + (ulong)kk, (ulong)d_in);\n\
            for (uint cj = 0u; cj < 2u; cj++)\n\
                simdgroup_load(B[cj], wsh + (cj * 8u) * 256u + kk, 256, ulong2(0, 0), true);\n\
            for (uint ci = 0u; ci < 2u; ci++)\n\
                for (uint cj = 0u; cj < 2u; cj++)\n\
                    simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    for (uint ci = 0u; ci < 2u; ci++)\n\
        for (uint cj = 0u; cj < 2u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(m0 + ci * 8u) * (ulong)d_out + (ulong)(n0 + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma16 compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mma16", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma16 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma16 pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mma16_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mma16_pipeline.get().unwrap())
    }

    /// Lever B, 16×16 tile with HALF-precision A/B (the llama.cpp `mul_mm` idiom). Both the
    /// dequanted weights AND the f32→half-converted activations are staged in threadgroup
    /// memory, loaded as `simdgroup_half8x8`, and multiplied into `simdgroup_float8x8`
    /// accumulators (f32 accumulation preserves coherence). Halving A/B width halves register
    /// + shared-memory bandwidth pressure, so the wider tile can win. Requires rows%16==0,
    /// d_out%16==0, d_in%256==0.
    pub(crate) fn ensure_glm_matmul_q4_k_mma16h_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mma16h_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q4_k_mma16h(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 16u;\n\
    const uint m0 = tgpig.y * 16u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup half wsh[16 * 256];\n\
    threadgroup half xsh[16 * 256];\n\
    simdgroup_float8x8 acc[2][2];\n\
    for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 2u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint pp = 0u; pp < 4u; pp++) {\n\
            uint pi = tiisg + pp * 32u;\n\
            uint r = pi >> 3;\n\
            uint isb = pi & 7u;\n\
            device const uchar *blk = w + (ulong)(n0 + r) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
            ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
            ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
            float dd = (float)as_type<half>(db);\n\
            float dmin = (float)as_type<half>(mb);\n\
            device const uchar *scales = blk + 4;\n\
            device const uchar *qs = blk + 16;\n\
            uchar sc, mn;\n\
            if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
            else {\n\
                sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
            }\n\
            float dl = dd * (float)sc;\n\
            float ml = dmin * (float)mn;\n\
            device const uchar *q = qs + (isb / 2u) * 32u;\n\
            uint hi = isb & 1u;\n\
            for (uint kk = 0u; kk < 32u; kk++) {\n\
                uint nib = (hi == 0u) ? (uint)(q[kk] & 0xFu) : (uint)(q[kk] >> 4);\n\
                wsh[r * 256u + isb * 32u + kk] = (half)(dl * (float)nib - ml);\n\
            }\n\
        }\n\
        for (uint idx = tiisg; idx < 16u * 256u; idx += 32u) {\n\
            uint m = idx >> 8;\n\
            uint k = idx & 255u;\n\
            xsh[idx] = (half)x[(ulong)(m0 + m) * (ulong)d_in + (ulong)b * 256ul + (ulong)k];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint kk = 0u; kk < 256u; kk += 8u) {\n\
            simdgroup_half8x8 A[2], B[2];\n\
            for (uint ci = 0u; ci < 2u; ci++)\n\
                simdgroup_load(A[ci], xsh + (ci * 8u) * 256u + kk, 256);\n\
            for (uint cj = 0u; cj < 2u; cj++)\n\
                simdgroup_load(B[cj], wsh + (cj * 8u) * 256u + kk, 256, ulong2(0, 0), true);\n\
            for (uint ci = 0u; ci < 2u; ci++)\n\
                for (uint cj = 0u; cj < 2u; cj++)\n\
                    simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    for (uint ci = 0u; ci < 2u; ci++)\n\
        for (uint cj = 0u; cj < 2u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(m0 + ci * 8u) * (ulong)d_out + (ulong)(n0 + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma16h compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mma16h", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma16h lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma16h pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mma16h_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mma16h_pipeline.get().unwrap())
    }

    /// Lever B, 32×32 tile with HALF-precision A/B, one simdgroup owning a 4×4 array of
    /// `simdgroup_float8x8` accumulators (16 accumulators — same count as the 64×64 kernel's
    /// per-simdgroup grid but with HALF-width A/B tiles and a subblock-streamed shared buffer
    /// to slash register + shared pressure). 4× A/B reuse. Requires rows%32==0, d_out%32==0,
    /// d_in%256==0.
    /// Q6_K twin of the ggml-shaped `mm` GEMM — identical tiling/staging, Q6_K dequant.
    ///
    /// ffn_down and attn_v are Q6_K in a Q4_K_M model (~27% of per-layer GEMM FLOPs) and were
    /// still on the older tiled kernel after the Q4_K port.
    ///
    /// Structure that differs from our `mma32h` (32×32, ONE simdgroup, 16 accumulators):
    ///   * 64(d_out) × 32(rows) output tile per threadgroup, 128 threads = 4 simdgroups (2×2).
    ///     Scaling by ADDING simdgroups, not by growing the per-simdgroup tile — our 64×64
    ///     variant was the slowest of all, i.e. we had already hit the register wall.
    ///   * 8 accumulators per simdgroup (4 feature × 2 token), vs our 16.
    ///   * Both tiles staged 8×8 BLOCK-INTERLEAVED (`64*ib + 8*ly + lx`), so every fragment
    ///     load is stride-8 and `transpose=false`. Ours loads B transposed from a stride-32
    ///     row-major tile on every step.
    ///   * A blocks are K-major, B blocks token-major — that asymmetry is what makes both
    ///     loads untransposed while `simdgroup_multiply_accumulate(mc, mb, ma, mc)` still
    ///     produces C[token][feature].
    ///
    /// Requires d_out%64==0, rows%32==0, d_in%32==0 (all true for the Qwen prefill shapes);
    /// callers fall back otherwise. Shared: 2048+1024 halves = 6 KB.
    pub(crate) fn ensure_glm_matmul_q6_k_mm_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q6_k_mm_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q6_k_mm(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint3  tgpig [[threadgroup_position_in_grid]],\n\
        ushort tiitg [[thread_index_in_threadgroup]],\n\
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n\
    threadgroup half sa[2048];\n\
    threadgroup half sb[1024];\n\
    const uint r0 = tgpig.y * 64u;\n\
    const uint r1 = tgpig.x * 32u;\n\
    const uint n_blk = d_in / 256u;\n\
    const ushort lr0 = tiitg / 2u;\n\
    const ushort il0 = tiitg % 2u;\n\
    const ushort lr1 = tiitg / 4u;\n\
    const ushort iy  = 8u * (tiitg % 4u);\n\
    simdgroup_float8x8 mc[8];\n\
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);\n\
    for (uint loop_k = 0u; loop_k < d_in; loop_k += 32u) {\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        {\n\
            const uint kk = loop_k + 16u * il0;\n\
            const uint b = kk / 256u;\n\
            const uint j = kk % 256u;\n\

            device const uchar *blk = w + (ulong)(r0 + lr0) * (ulong)n_blk * 210ul + (ulong)b * 210ul;\n\
            /* Q6_K: ql[128] qh[64] scales[16] d(half)@208. For a 16-ALIGNED k base the\n\
               half, quarter (which) and sub-scale index are constant across the 16 values,\n\
               so everything hoists exactly as in the Q4_K twin. Expression copied from the\n\
               validated Q6_K matvec. */\n\
            ushort db = (ushort)blk[208] | ((ushort)blk[209] << 8);\n\
            const float dq6 = (float)as_type<half>(db);\n\
            device const uchar *ql = blk;\n\
            device const uchar *qh = blk + 128;\n\
            device const uchar *scales = blk + 192;\n\
            const uint half_i = j / 128u;\n\
            const uint rr = j % 128u;\n\
            const uint which = rr / 32u;\n\
            const uint l0 = rr % 32u;\n\
            device const uchar *ql_h = ql + half_i * 64u;\n\
            device const uchar *qh_h = qh + half_i * 32u;\n\
            device const uchar *sc6 = scales + half_i * 8u;\n\
            const uint sidx = (l0 / 16u) + which * 2u;\n\
            const float dsc = dq6 * (float)(char)sc6[sidx];\n\
            const ushort sy = lr0 / 8u;\n\
            const ushort lx = lr0 % 8u;\n\
            for (ushort i = 0; i < 16u; i++) {\n\
                const uint l = l0 + i;\n\
                int qv;\n\
                if (which == 0u)      qv = (int)(ql_h[l] & 0xFu)       | ((int)(qh_h[l] & 3u) << 4);\n\
                else if (which == 1u) qv = (int)(ql_h[l + 32u] & 0xFu) | ((int)((qh_h[l] >> 2) & 3u) << 4);\n\
                else if (which == 2u) qv = (int)(ql_h[l] >> 4)         | ((int)((qh_h[l] >> 4) & 3u) << 4);\n\
                else                  qv = (int)(ql_h[l + 32u] >> 4)   | ((int)((qh_h[l] >> 6) & 3u) << 4);\n\
                const half v = (half)(dsc * (float)(qv - 32));\n\
                const ushort sx = 2u * il0 + i / 8u;\n\
                const ushort ly = i % 8u;\n\
                const ushort ib = 8u * sx + sy;\n\
                sa[64u * ib + 8u * ly + lx] = v;\n\
            }\n\
        }\n\
        {\n\
            const ushort sx = tiitg % 4u;\n\
            const ushort sy = lr1 / 8u;\n\
            const ushort ly = lr1 % 8u;\n\
            const ushort ib = 4u * sx + sy;\n\
            device const float *yp = x + (ulong)(r1 + lr1) * (ulong)d_in + loop_k + iy;\n\
            for (ushort i = 0; i < 8u; i++) sb[64u * ib + 8u * ly + i] = (half)yp[i];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        threadgroup const half *lsma = sa + 4u * 64u * (sgitg % 2u);\n\
        threadgroup const half *lsmb = sb + 2u * 64u * (sgitg / 2u);\n\
        for (short ik = 0; ik < 4; ik++) {\n\
            simdgroup_half8x8 ma[4], mbv[2];\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 2; i++) simdgroup_load(mbv[i], lsmb + 64 * i, 8, 0, false);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mbv[i/4], ma[i%4], mc[i]);\n\
            lsma += 8 * 64;\n\
            lsmb += 4 * 64;\n\
        }\n\
    }\n\
    device float *C = out + (ulong)(r0 + 32u * (sgitg & 1u))\n\
                    + (ulong)(r1 + 16u * (sgitg >> 1)) * (ulong)d_out;\n\
    for (short i = 0; i < 8; i++)\n\
        simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)d_out * (i / 4), d_out, 0, false);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mm compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q6_k_mm", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mm lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mm pipeline failed: {}", e))?;
        let _ = self.glm_matmul_q6_k_mm_pipeline.set(pso);
        Ok(self.glm_matmul_q6_k_mm_pipeline.get().unwrap())
    }

    /// mm-shaped GEMM over PRE-DEQUANTIZED f16 weights.
    ///
    /// Identical tiling/staging to the Q4_K `mm` kernel; the only change is that the A tile is
    /// COPIED from an f16 weight buffer instead of being dequantized. Q6_K prefill matmuls ran
    /// at ~1.07 TFLOPS vs Q4_K's 7.6 purely because Q6_K's decode sits in the inner loop and is
    /// repeated for every output tile; hoisting it to load time (see `cached_q6_k_as_f16`) is
    /// what this kernel consumes. Values are bit-identical to what the Q6_K tiled kernel
    /// staged, so only the timing of the work changes.
    ///
    /// Structure that differs from our `mma32h` (32×32, ONE simdgroup, 16 accumulators):
    ///   * 64(d_out) × 32(rows) output tile per threadgroup, 128 threads = 4 simdgroups (2×2).
    ///     Scaling by ADDING simdgroups, not by growing the per-simdgroup tile — our 64×64
    ///     variant was the slowest of all, i.e. we had already hit the register wall.
    ///   * 8 accumulators per simdgroup (4 feature × 2 token), vs our 16.
    ///   * Both tiles staged 8×8 BLOCK-INTERLEAVED (`64*ib + 8*ly + lx`), so every fragment
    ///     load is stride-8 and `transpose=false`. Ours loads B transposed from a stride-32
    ///     row-major tile on every step.
    ///   * A blocks are K-major, B blocks token-major — that asymmetry is what makes both
    ///     loads untransposed while `simdgroup_multiply_accumulate(mc, mb, ma, mc)` still
    ///     produces C[token][feature].
    ///
    /// Requires d_out%64==0, rows%32==0, d_in%32==0 (all true for the Qwen prefill shapes);
    /// callers fall back otherwise. Shared: 2048+1024 halves = 6 KB.
    pub(crate) fn ensure_glm_matmul_f16_mm_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_f16_mm_pipeline.get() {
            return Ok(p);
        }
        let src = F16MM_TMPL.replace("{SUFFIX}", "");
        let src = src.as_str();
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16_mm compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_f16_mm", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16_mm lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16_mm pipeline failed: {}", e))?;
        let _ = self.glm_matmul_f16_mm_pipeline.set(pso);
        Ok(self.glm_matmul_f16_mm_pipeline.get().unwrap())
    }

    /// 64-row f16 GEMM — see [`F16MM64_TMPL`]. Requires rows%64==0.
    pub(crate) fn ensure_glm_matmul_f16_mm64_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_f16_mm64_pipeline.get() {
            return Ok(p);
        }
        let src = F16MM64_TMPL.replace("{SUFFIX}", "64");
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16_mm64 compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_f16_mm64", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16_mm64 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_f16_mm64 pipeline failed: {}", e))?;
        anyhow::ensure!(
            pso.max_total_threads_per_threadgroup() >= 128,
            "f16_mm64 admits only {} threads/threadgroup but dispatches 128 — register pressure",
            pso.max_total_threads_per_threadgroup()
        );
        let _ = self.glm_matmul_f16_mm64_pipeline.set(pso);
        Ok(self.glm_matmul_f16_mm64_pipeline.get().unwrap())
    }

    /// Q4_K GEMM shaped like ggml-metal's `kernel_mul_mm` (legacy non-tensor path), ported
    /// after reading the upstream source rather than from recollection.
    ///
    /// Structure that differs from our `mma32h` (32×32, ONE simdgroup, 16 accumulators):
    ///   * 64(d_out) × 32(rows) output tile per threadgroup, 128 threads = 4 simdgroups (2×2).
    ///     Scaling by ADDING simdgroups, not by growing the per-simdgroup tile — our 64×64
    ///     variant was the slowest of all, i.e. we had already hit the register wall.
    ///   * 8 accumulators per simdgroup (4 feature × 2 token), vs our 16.
    ///   * Both tiles staged 8×8 BLOCK-INTERLEAVED (`64*ib + 8*ly + lx`), so every fragment
    ///     load is stride-8 and `transpose=false`. Ours loads B transposed from a stride-32
    ///     row-major tile on every step.
    ///   * A blocks are K-major, B blocks token-major — that asymmetry is what makes both
    ///     loads untransposed while `simdgroup_multiply_accumulate(mc, mb, ma, mc)` still
    ///     produces C[token][feature].
    ///
    /// Requires d_out%64==0, rows%32==0, d_in%32==0 (all true for the Qwen prefill shapes);
    /// callers fall back otherwise. Shared: 2048+1024 halves = 6 KB.
    pub(crate) fn ensure_glm_matmul_q4_k_mm_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mm_pipeline.get() {
            return Ok(p);
        }
        let src = MM_Q4K_TMPL
            .replace("{PRELUDE}", "")
            .replace("{SUFFIX}", "")
            .replace(
                "{DIMDECL}",
                "        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
",
            )
            .replace("{XTYPE}", "float")
            .replace("{DIN}", "d_in")
            .replace("{DOUT}", "d_out");
        let src = src.as_str();
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mm", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm pipeline failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mm_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mm_pipeline.get().unwrap())
    }

    /// 64-row `mm` GEMM — see [`MM64_Q4K_TMPL`]. Requires rows%64==0 (the caller falls back to
    /// the 32-row kernel otherwise; the padded tail chunk is a multiple of 32, NOT 64).
    pub(crate) fn ensure_glm_matmul_q4_k_mm64_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mm64_pipeline.get() {
            return Ok(p);
        }
        let src = MM64_Q4K_TMPL
            .replace("{PRELUDE}", "")
            .replace("{SUFFIX}", "64")
            .replace(
                "{DIMDECL}",
                "        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
",
            )
            .replace("{XTYPE}", "float")
            .replace("{DIN}", "d_in")
            .replace("{DOUT}", "d_out");
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm64 compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mm64", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm64 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm64 pipeline failed: {}", e))?;
        // Register pressure is the known risk here (mc[16] = 32 floats/lane). Surface it: a
        // maxTPT below the 128 threads we dispatch would make the pipeline unusable, and a
        // low value is the spilling signature that killed the earlier T64 variant.
        if std::env::var("DS4_QWEN_MM64_PROF").as_deref() == Ok("1") {
            eprintln!(
                "ds4-mm64: maxTotalThreadsPerThreadgroup={} threadExecutionWidth={}",
                pso.max_total_threads_per_threadgroup(),
                pso.thread_execution_width()
            );
        }
        anyhow::ensure!(
            pso.max_total_threads_per_threadgroup() >= 128,
            "mm64 pipeline admits only {} threads/threadgroup but the kernel dispatches 128 \
             — register pressure exceeded the limit",
            pso.max_total_threads_per_threadgroup()
        );
        let _ = self.glm_matmul_q4_k_mm64_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mm64_pipeline.get().unwrap())
    }

    /// Print pipeline reflection for our Q4_K GEMM variants (register pressure + tgmem).
    pub fn report_qwen_gemm_pipeline_stats(&self) {
        let row = |n: &str, p: &metal::ComputePipelineState| {
            println!(
                "{:>34} {:>8} {:>8} {:>10}",
                n,
                p.max_total_threads_per_threadgroup(),
                p.thread_execution_width(),
                p.static_threadgroup_memory_length()
            );
        };
        if let Ok(p) = self.ensure_glm_matmul_q4_k_mm_pipeline() {
            row("ours mm (32-row)", p);
        }
        if let Ok(p) = self.ensure_glm_matmul_q4_k_mm64_pipeline() {
            row("ours mm64", p);
        }
        if let Ok(p) = self.ensure_glm_matmul_q4_k_mm64d_pipeline() {
            row("ours mm64d (DEFAULT)", p);
        }
    }

    /// Compile a FOREIGN Metal source and report stats for ggml's `kernel_mul_mm_q4_K_f32`.
    /// Its function constants (FC_MUL_MM = 700) must all be supplied or pipeline creation fails.
    pub fn report_foreign_mul_mm_stats(&self, src: &str) {
        let options = metal::CompileOptions::new();
        let lib = match self.device.new_library_with_source(src, &options) {
            Ok(l) => l,
            Err(e) => {
                println!("  foreign compile FAILED: {e}");
                return;
            }
        };
        let fcv = metal::FunctionConstantValues::new();
        let bc_inp = false;
        let bc_out = false;
        let ne12: i16 = 1;
        let ne13: i16 = 1;
        let r2: i16 = 1;
        let r3: i16 = 1;
        fcv.set_constant_value_at_index(
            &bc_inp as *const _ as *const _,
            metal::MTLDataType::Bool,
            700,
        );
        fcv.set_constant_value_at_index(
            &bc_out as *const _ as *const _,
            metal::MTLDataType::Bool,
            701,
        );
        fcv.set_constant_value_at_index(
            &ne12 as *const _ as *const _,
            metal::MTLDataType::Short,
            702,
        );
        fcv.set_constant_value_at_index(
            &ne13 as *const _ as *const _,
            metal::MTLDataType::Short,
            703,
        );
        fcv.set_constant_value_at_index(
            &r2 as *const _ as *const _,
            metal::MTLDataType::Short,
            704,
        );
        fcv.set_constant_value_at_index(
            &r3 as *const _ as *const _,
            metal::MTLDataType::Short,
            705,
        );
        let f = match lib.get_function("kernel_mul_mm_q4_K_f32", Some(fcv)) {
            Ok(f) => f,
            Err(e) => {
                println!("  foreign lookup FAILED: {e}");
                return;
            }
        };
        match self.device.new_compute_pipeline_state_with_function(&f) {
            Ok(p) => println!(
                "{:>34} {:>8} {:>8} {:>10}",
                "ggml kernel_mul_mm_q4_K_f32",
                p.max_total_threads_per_threadgroup(),
                p.thread_execution_width(),
                p.static_threadgroup_memory_length()
            ),
            Err(e) => println!("  foreign pipeline FAILED: {e}"),
        }
    }

    /// [`MM64D_Q4K_TMPL`] — mm64 plus the ggml dequant/unroll differences.
    pub(crate) fn ensure_glm_matmul_q4_k_mm64d_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mm64d_pipeline.get() {
            return Ok(p);
        }
        let src = MM64D_Q4K_TMPL
            .replace("{PRELUDE}", "")
            .replace("{TGPAD}", "")
            .replace("{SUFFIX}", "64d")
            .replace(
                "{DIMDECL}",
                "        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
",
            )
            .replace("{XTYPE}", "float")
            .replace("{DIN}", "d_in")
            .replace("{DOUT}", "d_out");
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm64d compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mm64d", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm64d lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm64d pipeline failed: {}", e))?;
        anyhow::ensure!(
            pso.max_total_threads_per_threadgroup() >= 128,
            "mm64d admits only {} threads/threadgroup but dispatches 128 — register pressure",
            pso.max_total_threads_per_threadgroup()
        );
        let _ = self.glm_matmul_q4_k_mm64d_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mm64d_pipeline.get().unwrap())
    }

    /// ⚠ OCCUPANCY PROBE — same GEMM, padded threadgroup memory. TIMING ONLY.
    ///
    /// Tests the MECHANISM before restructuring attention. Our attention kernel uses 29.5 KB of
    /// the 32 KB threadgroup budget (ONE threadgroup resident per core) and runs its simdgroup
    /// matmuls ~3x slower than this GEMM, which uses 8 KB (four resident). If tgmem-driven
    /// occupancy is what costs that 3x, padding THIS kernel to ~30 KB should collapse it
    /// similarly. If it does not, occupancy is not the explanation and the attention QB/tgmem
    /// restructure -- a large change with a real chance of losing -- is pointless.
    ///
    /// The pad is written and read so it cannot be optimised away.
    pub(crate) fn ensure_glm_matmul_q4_k_mm64d_tgpad_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mm64d_tgpad_pipeline.get() {
            return Ok(p);
        }
        // 8 KB (sa) + 4 KB (sb) + 18 KB pad = 30 KB, matching the attention kernel's footprint.
        let pad = "    threadgroup half tgpad[9216];\n\
    for (uint i = tiitg; i < 9216u; i += 128u) tgpad[i] = (half)(i & 7u);\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        let src = MM64D_Q4K_TMPL
            .replace("{PRELUDE}", "")
            .replace("{TGPAD}", pad)
            .replace("{SUFFIX}", "64dpad")
            .replace(
                "{DIMDECL}",
                "        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
",
            )
            .replace("{XTYPE}", "float")
            .replace("{DIN}", "d_in")
            .replace("{DOUT}", "d_out");
        // keep the pad live: fold one element into the output path
        let src = src.replace(
            "device float *C = out",
            "if (tgpad[tiitg] > (half)100.0h) { return; }\n\
    device float *C = out",
        );
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("mm64d_tgpad compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mm64dpad", None)
            .map_err(|e| anyhow::anyhow!("mm64d_tgpad lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("mm64d_tgpad pipeline failed: {}", e))?;
        eprintln!(
            "ds4-tgpad: maxTPT={} tgmem={} B",
            pso.max_total_threads_per_threadgroup(),
            pso.static_threadgroup_memory_length()
        );
        let _ = self.glm_matmul_q4_k_mm64d_tgpad_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mm64d_tgpad_pipeline.get().unwrap())
    }

    /// `mm` GEMM reading activations as **f16** instead of f32.
    ///
    /// WHY: the mul_mm grid is (rows/32) x (d_out/64), and every threadgroup in a column
    /// re-reads the same 32 activation rows — so `x` is read **d_out/64 times** (152x for the
    /// 2560x9728 ffn_gate shape). At rows=1024 that is 1.59 GB of activation traffic per
    /// matmul, which EXCEEDS the ~448 MB of Q4_K weight traffic. Halving it is the largest
    /// remaining bandwidth term. ggml does exactly this: its src1 is f16, converted once in a
    /// separate cpy pass, which is cheap against a d_out/64-fold re-read.
    ///
    /// BIT-IDENTICAL by construction: the f32 kernel stages `(half)yp[i]`, so the tile already
    /// held round-to-nearest-even halves. Pre-converting with the same rounding stores the
    /// SAME half values; only the load width changes. `(half)` applied to a half is identity,
    /// which is why one placeholder covers both variants and they cannot diverge.
    pub(crate) fn ensure_glm_matmul_q4_k_mm_xf16_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mm_xf16_pipeline.get() {
            return Ok(p);
        }
        let src = MM_Q4K_TMPL
            .replace("{PRELUDE}", "")
            .replace("{SUFFIX}", "_xf16")
            .replace(
                "{DIMDECL}",
                "        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
",
            )
            .replace("{XTYPE}", "half")
            .replace("{DIN}", "d_in")
            .replace("{DOUT}", "d_out");
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm_xf16 compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mm_xf16", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm_xf16 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm_xf16 pipeline failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mm_xf16_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mm_xf16_pipeline.get().unwrap())
    }

    /// FUNCTION-CONSTANT-SPECIALIZED `mm` GEMM: identical body to
    /// [`Self::ensure_glm_matmul_q4_k_mm_pipeline`] (same template, so it cannot drift), but
    /// `d_in`/`d_out` are compile-time constants rather than buffer-passed runtime uints.
    ///
    /// WHY: this is the largest remaining structural difference from ggml-metal, which
    /// specializes pervasively. With `d_in` a constant the `loop_k` trip count is known at
    /// compile time (the loop can unroll); with `d_out` a constant the output strides become
    /// immediates instead of runtime multiplies. Nothing about the arithmetic or its ORDER
    /// changes, so the result must be BIT-IDENTICAL — that is the gate, not a tolerance.
    ///
    /// One library, one pipeline per (d_in, d_out); a 4B model has ~6 distinct GEMM shapes.
    pub(crate) fn ensure_glm_matmul_q4_k_mm_fc_pipeline(
        &self,
        d_in: u32,
        d_out: u32,
    ) -> Result<metal::ComputePipelineState> {
        if let Ok(g) = self.glm_matmul_q4_k_mm_fc_pipelines.lock() {
            if let Some(p) = g.get(&(d_in, d_out)) {
                return Ok(p.clone());
            }
        }
        let lib = match self.glm_matmul_q4_k_mm_fc_lib.get() {
            Some(l) => l,
            None => {
                // `function_constant` values are substituted at get_function time, so ONE
                // library serves every shape; only the specialization differs.
                let src = MM_Q4K_TMPL
                    .replace(
                        "{PRELUDE}",
                        "constant uint D_IN  [[function_constant(0)]];\nconstant uint D_OUT [[function_constant(1)]];\n",
                    )
                    .replace("{SUFFIX}", "_fc")
                    .replace("{DIMDECL}", "")
                    .replace("{XTYPE}", "float")
                    .replace("{DIN}", "D_IN")
                    .replace("{DOUT}", "D_OUT");
                let options = metal::CompileOptions::new();
                let l = self
                    .device
                    .new_library_with_source(&src, &options)
                    .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm_fc compile failed: {}", e))?;
                let _ = self.glm_matmul_q4_k_mm_fc_lib.set(l);
                self.glm_matmul_q4_k_mm_fc_lib.get().unwrap()
            }
        };
        let fcv = metal::FunctionConstantValues::new();
        fcv.set_constant_value_at_index(&d_in as *const _ as *const _, metal::MTLDataType::UInt, 0);
        fcv.set_constant_value_at_index(
            &d_out as *const _ as *const _,
            metal::MTLDataType::UInt,
            1,
        );
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mm_fc", Some(fcv))
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm_fc lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mm_fc pipeline failed: {}", e))?;
        if let Ok(mut g) = self.glm_matmul_q4_k_mm_fc_pipelines.lock() {
            g.insert((d_in, d_out), pso.clone());
        }
        Ok(pso)
    }

    /// M256 twin of [`Self::ensure_glm_matmul_q4_k_mma32h_pipeline`]: same math, same
    /// per-output accumulation ORDER (so results are bit-identical), but eight simdgroups
    /// per threadgroup share one dequantized weight tile.
    ///
    /// Why: the 32-thread kernel's grid is (d_out/32) × (rows/32) and each threadgroup
    /// dequantizes its own W tile, so at a 256-row prefill chunk the SAME tile is decoded 8
    /// times. Q4_K dequant is scalar (nibble extract, scale, half-convert) and measured
    /// dominant over the simdgroup MACs it feeds, so that redundancy — not the matrix math —
    /// was the prefill bottleneck. Requires rows%256==0, d_out%32==0, d_in%256==0.
    pub(crate) fn ensure_glm_matmul_q4_k_mma32h_m256_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mma32h_m256_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q4_k_mma32h_m256(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sgiitg [[simdgroup_index_in_threadgroup]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 32u;\n\
    const uint m0 = tgpig.y * 256u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup half wsh[32 * 32];\n\
    threadgroup half xsh[256 * 32];\n\
    simdgroup_float8x8 acc[4][4];\n\
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            /* Cooperative W dequant: 256 threads over 32 rows x 32 k = 8 threads per row,\n\
               4 k-values each. Decoded ONCE and reused by all eight simdgroups. */\n\
            {\n\
                uint row = tpitg >> 3;\n\
                uint part = tpitg & 7u;\n\
                device const uchar *blk = w + (ulong)(n0 + row) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
                ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
                ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
                float dd = (float)as_type<half>(db);\n\
                float dmin = (float)as_type<half>(mb);\n\
                device const uchar *scales = blk + 4;\n\
                device const uchar *qs = blk + 16;\n\
                uchar sc, mn;\n\
                if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
                else {\n\
                    sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                    mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
                }\n\
                float dl = dd * (float)sc;\n\
                float ml = dmin * (float)mn;\n\
                device const uchar *q = qs + (isb / 2u) * 32u;\n\
                uint hi = isb & 1u;\n\
                for (uint kk = part * 4u; kk < part * 4u + 4u; kk++) {\n\
                    uint nib = (hi == 0u) ? (uint)(q[kk] & 0xFu) : (uint)(q[kk] >> 4);\n\
                    wsh[row * 32u + kk] = (half)(dl * (float)nib - ml);\n\
                }\n\
            }\n\
            const uint gk = b * 256u + isb * 32u;\n\
            for (uint idx = tpitg; idx < 256u * 32u; idx += 256u) {\n\
                uint m = idx >> 5;\n\
                uint k = idx & 31u;\n\
                xsh[idx] = (half)x[(ulong)(m0 + m) * (ulong)d_in + (ulong)gk + (ulong)k];\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
            /* Each simdgroup owns a disjoint 32-row slice; k-order matches mma32h exactly. */\n\
            threadgroup const half *xbase = xsh + (ulong)sgiitg * 32u * 32u;\n\
            for (uint kk = 0u; kk < 32u; kk += 8u) {\n\
                simdgroup_half8x8 A[4], B[4];\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    simdgroup_load(A[ci], xbase + (ci * 8u) * 32u + kk, 32);\n\
                for (uint cj = 0u; cj < 4u; cj++)\n\
                    simdgroup_load(B[cj], wsh + (cj * 8u) * 32u + kk, 32, ulong2(0, 0), true);\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    for (uint cj = 0u; cj < 4u; cj++)\n\
                        simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
    }\n\
    const uint mbase = m0 + sgiitg * 32u;\n\
    for (uint ci = 0u; ci < 4u; ci++)\n\
        for (uint cj = 0u; cj < 4u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(mbase + ci * 8u) * (ulong)d_out + (ulong)(n0 + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma32h_m256 compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mma32h_m256", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma32h_m256 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| {
                anyhow::anyhow!("glm_matmul_q4_k_mma32h_m256 pipeline build failed: {}", e)
            })?;
        let _ = self.glm_matmul_q4_k_mma32h_m256_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mma32h_m256_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matmul_q4_k_mma32h_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q4_k_mma32h_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q4_k_mma32h(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 32u;\n\
    const uint m0 = tgpig.y * 32u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup half wsh[32 * 32];\n\
    threadgroup half xsh[32 * 32];\n\
    simdgroup_float8x8 acc[4][4];\n\
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            {\n\
                uint row = tiisg;\n\
                device const uchar *blk = w + (ulong)(n0 + row) * (ulong)n_blk * 144ul + (ulong)b * 144ul;\n\
                ushort db = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
                ushort mb = (ushort)blk[2] | ((ushort)blk[3] << 8);\n\
                float dd = (float)as_type<half>(db);\n\
                float dmin = (float)as_type<half>(mb);\n\
                device const uchar *scales = blk + 4;\n\
                device const uchar *qs = blk + 16;\n\
                uchar sc, mn;\n\
                if (isb < 4u) { sc = scales[isb] & 63u; mn = scales[isb + 4u] & 63u; }\n\
                else {\n\
                    sc = (scales[isb + 4u] & 0xFu) | ((scales[isb - 4u] >> 6) << 4);\n\
                    mn = (scales[isb + 4u] >> 4) | ((scales[isb] >> 6) << 4);\n\
                }\n\
                float dl = dd * (float)sc;\n\
                float ml = dmin * (float)mn;\n\
                device const uchar *q = qs + (isb / 2u) * 32u;\n\
                uint hi = isb & 1u;\n\
                for (uint kk = 0u; kk < 32u; kk++) {\n\
                    uint nib = (hi == 0u) ? (uint)(q[kk] & 0xFu) : (uint)(q[kk] >> 4);\n\
                    wsh[row * 32u + kk] = (half)(dl * (float)nib - ml);\n\
                }\n\
            }\n\
            const uint gk = b * 256u + isb * 32u;\n\
            for (uint idx = tiisg; idx < 32u * 32u; idx += 32u) {\n\
                uint m = idx >> 5;\n\
                uint k = idx & 31u;\n\
                xsh[idx] = (half)x[(ulong)(m0 + m) * (ulong)d_in + (ulong)gk + (ulong)k];\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
            for (uint kk = 0u; kk < 32u; kk += 8u) {\n\
                simdgroup_half8x8 A[4], B[4];\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    simdgroup_load(A[ci], xsh + (ci * 8u) * 32u + kk, 32);\n\
                for (uint cj = 0u; cj < 4u; cj++)\n\
                    simdgroup_load(B[cj], wsh + (cj * 8u) * 32u + kk, 32, ulong2(0, 0), true);\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    for (uint cj = 0u; cj < 4u; cj++)\n\
                        simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
    }\n\
    for (uint ci = 0u; ci < 4u; ci++)\n\
        for (uint cj = 0u; cj < 4u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(m0 + ci * 8u) * (ulong)d_out + (ulong)(n0 + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma32h compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matmul_q4_k_mma32h", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma32h lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q4_k_mma32h pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q4_k_mma32h_pipeline.set(pso);
        Ok(self.glm_matmul_q4_k_mma32h_pipeline.get().unwrap())
    }

    /// Tiled Q6_K GEMM — the prefill lever. Structure mirrors the Q4_K `mma32h` kernel
    /// (32×32 tile, one simdgroup, half A/B, f32 accumulators); only the dequant differs.
    ///
    /// The dequant expression is copied verbatim from the validated Q6_K matvec
    /// (`ensure_glm_matmul_q6_k_pipeline`) so the VALUES are identical; only the summation
    /// ORDER differs (k-sequential here vs the matvec's n/l/which walk), so results are
    /// close-but-not-bit-identical and are gated numerically by
    /// `tests/q6_k_tiled_matches_matvec.rs`.
    ///
    /// Superblock (210 B / 256 weights): ql[128] qh[64] scales[16] d(half)@208.
    /// Weight j maps as half=j/128, l=j%32, which=(j%128)/32.
    pub(crate) fn ensure_glm_matmul_q6_k_mma32h_m256_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q6_k_mma32h_m256_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q6_k_mma32h_m256(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sgiitg [[simdgroup_index_in_threadgroup]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 32u;\n\
    const uint m0 = tgpig.y * 256u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup half wsh[32 * 32];\n\
    threadgroup half xsh[256 * 32];\n\
    simdgroup_float8x8 acc[4][4];\n\
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            {\n\
                uint row = tpitg >> 3;\n\
                uint part = tpitg & 7u;\n\
                device const uchar *blk = w + (ulong)(n0 + row) * (ulong)n_blk * 210ul + (ulong)b * 210ul;\n\
                device const uchar *ql = blk;\n\
                device const uchar *qh = blk + 128;\n\
                device const uchar *scales = blk + 192;\n\
                ushort db = (ushort)blk[208] | ((ushort)blk[209] << 8);\n\
                float dq = (float)as_type<half>(db);\n\
                for (uint kk = part * 4u; kk < part * 4u + 4u; kk++) {\n\
                    uint j = isb * 32u + kk;\n\
                    uint half_i = j / 128u;\n\
                    uint r = j % 128u;\n\
                    uint l = r % 32u;\n\
                    uint which = r / 32u;\n\
                    device const uchar *ql_h = ql + half_i * 64u;\n\
                    device const uchar *qh_h = qh + half_i * 32u;\n\
                    device const uchar *sc = scales + half_i * 8u;\n\
                    uint is = l / 16u;\n\
                    int qv; uint si;\n\
                    if (which == 0u)      { qv = (int)(ql_h[l] & 0xFu)        | ((int)(qh_h[l] & 3u) << 4);        si = is; }\n\
                    else if (which == 1u) { qv = (int)(ql_h[l + 32u] & 0xFu)  | ((int)((qh_h[l] >> 2) & 3u) << 4); si = is + 2u; }\n\
                    else if (which == 2u) { qv = (int)(ql_h[l] >> 4)          | ((int)((qh_h[l] >> 4) & 3u) << 4); si = is + 4u; }\n\
                    else                  { qv = (int)(ql_h[l + 32u] >> 4)    | ((int)((qh_h[l] >> 6) & 3u) << 4); si = is + 6u; }\n\
                    wsh[row * 32u + kk] = (half)(dq * (float)(char)sc[si] * (float)(qv - 32));\n\
                }\n\
            }\n\
            const uint gk = b * 256u + isb * 32u;\n\
            for (uint idx = tpitg; idx < 256u * 32u; idx += 256u) {\n\
                uint m = idx >> 5;\n\
                uint k = idx & 31u;\n\
                xsh[idx] = (half)x[(ulong)(m0 + m) * (ulong)d_in + (ulong)gk + (ulong)k];\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
            threadgroup const half *xbase = xsh + (ulong)sgiitg * 32u * 32u;\n\
            for (uint kk = 0u; kk < 32u; kk += 8u) {\n\
                simdgroup_half8x8 A[4], B[4];\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    simdgroup_load(A[ci], xbase + (ci * 8u) * 32u + kk, 32);\n\
                for (uint cj = 0u; cj < 4u; cj++)\n\
                    simdgroup_load(B[cj], wsh + (cj * 8u) * 32u + kk, 32, ulong2(0, 0), true);\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    for (uint cj = 0u; cj < 4u; cj++)\n\
                        simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
    }\n\
    const uint mbase = m0 + sgiitg * 32u;\n\
    for (uint ci = 0u; ci < 4u; ci++)\n\
        for (uint cj = 0u; cj < 4u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(mbase + ci * 8u) * (ulong)d_out + (ulong)(n0 + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mma32h_m256 compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q6_k_mma32h_m256", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mma32h_m256 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| {
                anyhow::anyhow!("glm_matmul_q6_k_mma32h_m256 pipeline build failed: {}", e)
            })?;
        let _ = self.glm_matmul_q6_k_mma32h_m256_pipeline.set(pso);
        Ok(self.glm_matmul_q6_k_mma32h_m256_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matmul_q6_k_mma32h_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q6_k_mma32h_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matmul_q6_k_mma32h(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &d_in  [[buffer(3)]],\n\
        constant uint      &d_out [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint2  tgpig [[threadgroup_position_in_grid]],\n\
        uint   tiisg [[thread_index_in_simdgroup]]) {\n\
    const uint n0 = tgpig.x * 32u;\n\
    const uint m0 = tgpig.y * 32u;\n\
    if (n0 >= d_out || m0 >= rows) return;\n\
    const uint n_blk = d_in / 256u;\n\
    threadgroup half wsh[32 * 32];\n\
    threadgroup half xsh[32 * 32];\n\
    simdgroup_float8x8 acc[4][4];\n\
    for (uint i = 0u; i < 4u; i++) for (uint j = 0u; j < 4u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    for (uint b = 0u; b < n_blk; b++) {\n\
        for (uint isb = 0u; isb < 8u; isb++) {\n\
            {\n\
                uint row = tiisg;\n\
                device const uchar *blk = w + (ulong)(n0 + row) * (ulong)n_blk * 210ul + (ulong)b * 210ul;\n\
                device const uchar *ql = blk;\n\
                device const uchar *qh = blk + 128;\n\
                device const uchar *scales = blk + 192;\n\
                ushort db = (ushort)blk[208] | ((ushort)blk[209] << 8);\n\
                float dq = (float)as_type<half>(db);\n\
                for (uint kk = 0u; kk < 32u; kk++) {\n\
                    uint j = isb * 32u + kk;\n\
                    uint half_i = j / 128u;\n\
                    uint r = j % 128u;\n\
                    uint l = r % 32u;\n\
                    uint which = r / 32u;\n\
                    device const uchar *ql_h = ql + half_i * 64u;\n\
                    device const uchar *qh_h = qh + half_i * 32u;\n\
                    device const uchar *sc = scales + half_i * 8u;\n\
                    uint is = l / 16u;\n\
                    int qv; uint si;\n\
                    if (which == 0u)      { qv = (int)(ql_h[l] & 0xFu)        | ((int)(qh_h[l] & 3u) << 4);        si = is; }\n\
                    else if (which == 1u) { qv = (int)(ql_h[l + 32u] & 0xFu)  | ((int)((qh_h[l] >> 2) & 3u) << 4); si = is + 2u; }\n\
                    else if (which == 2u) { qv = (int)(ql_h[l] >> 4)          | ((int)((qh_h[l] >> 4) & 3u) << 4); si = is + 4u; }\n\
                    else                  { qv = (int)(ql_h[l + 32u] >> 4)    | ((int)((qh_h[l] >> 6) & 3u) << 4); si = is + 6u; }\n\
                    wsh[row * 32u + kk] = (half)(dq * (float)(char)sc[si] * (float)(qv - 32));\n\
                }\n\
            }\n\
            const uint gk = b * 256u + isb * 32u;\n\
            for (uint idx = tiisg; idx < 32u * 32u; idx += 32u) {\n\
                uint m = idx >> 5;\n\
                uint k = idx & 31u;\n\
                xsh[idx] = (half)x[(ulong)(m0 + m) * (ulong)d_in + (ulong)gk + (ulong)k];\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
            for (uint kk = 0u; kk < 32u; kk += 8u) {\n\
                simdgroup_half8x8 A[4], B[4];\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    simdgroup_load(A[ci], xsh + (ci * 8u) * 32u + kk, 32);\n\
                for (uint cj = 0u; cj < 4u; cj++)\n\
                    simdgroup_load(B[cj], wsh + (cj * 8u) * 32u + kk, 32, ulong2(0, 0), true);\n\
                for (uint ci = 0u; ci < 4u; ci++)\n\
                    for (uint cj = 0u; cj < 4u; cj++)\n\
                        simdgroup_multiply_accumulate(acc[ci][cj], A[ci], B[cj], acc[ci][cj]);\n\
            }\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
    }\n\
    for (uint ci = 0u; ci < 4u; ci++)\n\
        for (uint cj = 0u; cj < 4u; cj++)\n\
            simdgroup_store(acc[ci][cj], out + (ulong)(m0 + ci * 8u) * (ulong)d_out + (ulong)(n0 + cj * 8u), (ulong)d_out);\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mma32h compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_matmul_q6_k_mma32h", None)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mma32h lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_matmul_q6_k_mma32h pipeline build failed: {}", e))?;
        let _ = self.glm_matmul_q6_k_mma32h_pipeline.set(pso);
        Ok(self.glm_matmul_q6_k_mma32h_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_matmul_q6_k_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matmul_q6_k_pipeline.get() {
            return Ok(p);
        }
        let body = "\
device const uchar *ql = blk;\n\
device const uchar *qh = blk + 128;\n\
device const uchar *scales = blk + 192;\n\
ushort db = (ushort)blk[208] | ((ushort)blk[209] << 8);\n\
float d = (float)as_type<half>(db);\n\
for (uint n = 0u; n < 256u; n += 128u) {\n\
    device const uchar *ql_h = ql + n / 2u;\n\
    device const uchar *qh_h = qh + n / 4u;\n\
    device const uchar *sc = scales + n / 16u;\n\
    for (uint l = 0u; l < 32u; l++) {\n\
        uint is = l / 16u;\n\
        int q1 = (int)(ql_h[l] & 0xFu) | ((int)(qh_h[l] & 3u) << 4);\n\
        int q2 = (int)(ql_h[l + 32u] & 0xFu) | ((int)((qh_h[l] >> 2) & 3u) << 4);\n\
        int q3 = (int)(ql_h[l] >> 4) | ((int)((qh_h[l] >> 4) & 3u) << 4);\n\
        int q4 = (int)(ql_h[l + 32u] >> 4) | ((int)((qh_h[l] >> 6) & 3u) << 4);\n\
        uint p = kbase + n + l;\n\
        acc += d * (float)(char)sc[is]      * (float)(q1 - 32) * xr[p];\n\
        acc += d * (float)(char)sc[is + 2u] * (float)(q2 - 32) * xr[p + 32u];\n\
        acc += d * (float)(char)sc[is + 4u] * (float)(q3 - 32) * xr[p + 64u];\n\
        acc += d * (float)(char)sc[is + 6u] * (float)(q4 - 32) * xr[p + 96u];\n\
    }\n\
}";
        let pso = self.compile_glm_matmul("ds4_kernel_glm_matmul_q6_k", 256, 210, body)?;
        let _ = self.glm_matmul_q6_k_pipeline.set(pso);
        Ok(self.glm_matmul_q6_k_pipeline.get().unwrap())
    }

    /// Batched Q5_K matmul (`[rows×d_in]`@Wᵀ→`[rows×d_out]`); bit-identical to per-row glm_matvec_q5_k.
    pub(crate) fn glm_matmul_q5_k_impl(
        &self,
        w: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let p = self.ensure_glm_matmul_q5_k_pipeline()?.to_owned();
        self.glm_matmul_qk_impl(
            w,
            x,
            rows,
            d_in,
            d_out,
            &p,
            256,
            176,
            "glm_matmul_q5_k_impl",
        )
    }
    /// Batched Q4_K matmul; bit-identical to per-row glm_matvec_q4_k.
    pub(crate) fn glm_matmul_q4_k_impl(
        &self,
        w: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let p = self.ensure_glm_matmul_q4_k_pipeline()?.to_owned();
        self.glm_matmul_qk_impl(
            w,
            x,
            rows,
            d_in,
            d_out,
            &p,
            256,
            144,
            "glm_matmul_q4_k_impl",
        )
    }
    /// Batched Q6_K matmul; bit-identical to per-row glm_matvec_q6_k.
    pub(crate) fn glm_matmul_q6_k_impl(
        &self,
        w: &[u8],
        x: &[f32],
        rows: usize,
        d_in: usize,
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let p = self.ensure_glm_matmul_q6_k_pipeline()?.to_owned();
        self.glm_matmul_qk_impl(
            w,
            x,
            rows,
            d_in,
            d_out,
            &p,
            256,
            210,
            "glm_matmul_q6_k_impl",
        )
    }

    /// Q8_0 (34 B/32 w) inline-dequant matvec.
    pub(crate) fn glm_matvec_q8_0_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let p = self.ensure_glm_matvec_q8_0_pipeline()?.to_owned();
        self.glm_matvec_qk(w_bytes, x, d_out, &p, 32, 34, "glm_matvec_q8_0_impl")
    }
    /// Q5_K (176 B/256 w) inline-dequant matvec.
    pub(crate) fn glm_matvec_q5_k_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let p = self.ensure_glm_matvec_q5_k_pipeline()?.to_owned();
        self.glm_matvec_qk(w_bytes, x, d_out, &p, 256, 176, "glm_matvec_q5_k_impl")
    }
    /// Q4_K (144 B/256 w) inline-dequant matvec — lm_head.
    pub(crate) fn glm_matvec_q4_k_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        if std::env::var("DS4_Q4K_SIMD").as_deref() == Ok("1") {
            return self.glm_matvec_q4_k_simd(w_bytes, x, d_out);
        }
        let p = self.ensure_glm_matvec_q4_k_pipeline()?.to_owned();
        self.glm_matvec_qk(w_bytes, x, d_out, &p, 256, 144, "glm_matvec_q4_k_impl")
    }
    /// Q6_K (210 B/256 w) inline-dequant matvec — shared-down expert.
    pub(crate) fn glm_matvec_q6_k_impl(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let p = self.ensure_glm_matvec_q6_k_pipeline()?.to_owned();
        self.glm_matvec_qk(w_bytes, x, d_out, &p, 256, 210, "glm_matvec_q6_k_impl")
    }

    /// Shared dispatch for the dense k-quant matvecs (Q8_0/Q5_K/Q4_K/Q6_K). One
    /// threadgroup per row, reducing over the `d_in/{wpb}` blocks of `bpb` bytes —
    /// same shape as the IQ kernels.
    #[allow(clippy::too_many_arguments)]
    fn glm_matvec_qk(
        &self,
        w_bytes: &[u8],
        x: &[f32],
        d_out: usize,
        pipeline: &metal::ComputePipelineState,
        wpb: usize,
        bpb: usize,
        label: &str,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(
            d_in % wpb == 0,
            "glm_matvec_qk: d_in {d_in} not a multiple of {wpb}"
        );
        anyhow::ensure!(d_out > 0 && d_in > 0, "glm_matvec_qk: empty dims");
        let n_blk = d_in / wpb;
        let expect = d_out * n_blk * bpb;
        anyhow::ensure!(
            w_bytes.len() == expect,
            "glm_matvec_qk: w_bytes {} != d_out*n_blk*{bpb} ({d_out}*{n_blk}*{bpb}={expect})",
            w_bytes.len()
        );
        let w_buf = self.cached_q8_0_raw_buffer(w_bytes);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, d_out);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = d_in as u32;
        let dou = d_out as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(d_out as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, label);
        Ok(unsafe { read_buffer::<f32>(&out_buf, d_out) })
    }

    // ──────────── matvec_multi (absorb-fusion: W·X for N vectors) ────────────
    //
    // out[t,o] = Σ_k W[o,k]·X[t,k] for t<n, o<out_dim — one weight applied to N
    // input vectors in ONE dispatch (n*out_dim threadgroups). Replaces the MLA
    // absorb's per-position matvec loop (was 64 heads × n_kv × 2 dispatches; now
    // 64 × 2, constant in n_kv).

    pub(crate) fn ensure_glm_matvec_multi_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_multi_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_multi(\n\
        device const float *w      [[buffer(0)]],\n\
        device const float *x      [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        constant uint      &in_dim [[buffer(3)]],\n\
        constant uint      &out_dim[[buffer(4)]],\n\
        constant uint      &n      [[buffer(5)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (gid >= n * out_dim) return;\n\
    uint t = gid / out_dim;\n\
    uint o = gid % out_dim;\n\
    device const float *wr = w + (ulong)o * in_dim;\n\
    device const float *xr = x + (ulong)t * in_dim;\n\
    float acc = 0.0f;\n\
    for (uint k = lid; k < in_dim; k += tcnt) acc += wr[k] * xr[k];\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[t * out_dim + o] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_multi library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_multi", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_multi function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_multi pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_multi_pipeline.set(pso);
        Ok(self.glm_matvec_multi_pipeline.get().unwrap())
    }

    /// `out[t,o] = Σ_k W[o,k]·X[t,k]` — weight `[out_dim×in_dim]` applied to `n`
    /// input vectors `x` (`[n×in_dim]`) → `[n×out_dim]`, one dispatch.
    pub(crate) fn glm_matvec_multi_impl(
        &self,
        w: &[f32],
        x: &[f32],
        in_dim: usize,
        out_dim: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            w.len() == out_dim * in_dim,
            "matvec_multi: w {} != {out_dim}*{in_dim}",
            w.len()
        );
        anyhow::ensure!(
            x.len() == n * in_dim,
            "matvec_multi: x {} != {n}*{in_dim}",
            x.len()
        );
        anyhow::ensure!(
            in_dim > 0 && out_dim > 0 && n > 0,
            "matvec_multi: empty dims"
        );
        let pipeline = self.ensure_glm_matvec_multi_pipeline()?.to_owned();
        let w_buf = new_input_buffer(&self.device, w);
        let x_buf = new_input_buffer(&self.device, x);
        let out_buf = new_output_buffer::<f32>(&self.device, n * out_dim);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < in_dim as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let di = in_dim as u32;
        let dou = out_dim as u32;
        let nn = n as u32;
        enc.set_bytes(3, 4, &di as *const _ as *const _);
        enc.set_bytes(4, 4, &dou as *const _ as *const _);
        enc.set_bytes(5, 4, &nn as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((n * out_dim) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_multi_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, n * out_dim) })
    }

    // ──────────── absorb (in-kernel k_abs/v_abs over all heads) ──────────────
    //
    // out[(hh*n_kv + t)*out_dim + o] = Σ_l W[o*s_dd + l*s_l + hh*s_hh]·latent[t,l]
    // for all hh<nh, t<n_kv, o<out_dim — ONE dispatch reads k_b/v_b RAW with the
    // per-head strides (k_b dims [qk_nope,kv_lora,nh]: s_dd=1,s_l=qk_nope,
    // s_hh=qk_nope*kv_lora; v_b [kv_lora,vhd,nh]: s_dd=kv_lora,s_l=1,s_hh=kv_lora*
    // vhd). Output IS the k_abs/v_abs layout — no host eqh_t/uoh build, no scatter.

    pub(crate) fn ensure_glm_absorb_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_absorb_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_absorb(\n\
        device const float *w      [[buffer(0)]],\n\
        device const float *latent [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        constant uint &kv_lora [[buffer(3)]],\n\
        constant uint &out_dim [[buffer(4)]],\n\
        constant uint &n_kv    [[buffer(5)]],\n\
        constant uint &nh      [[buffer(6)]],\n\
        constant uint &s_dd    [[buffer(7)]],\n\
        constant uint &s_l     [[buffer(8)]],\n\
        constant uint &s_hh    [[buffer(9)]],\n\
        constant uint &lat_base   [[buffer(10)]],\n\
        constant uint &out_stride [[buffer(11)]],\n\
        constant uint &out_base   [[buffer(12)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (gid >= nh * n_kv * out_dim) return;\n\
    uint o  = gid % out_dim;\n\
    uint tmp= gid / out_dim;\n\
    uint t  = tmp % n_kv;\n\
    uint hh = tmp / n_kv;\n\
    device const float *lat = latent + (ulong)(lat_base + t) * kv_lora;\n\
    ulong wbase = (ulong)o * s_dd + (ulong)hh * s_hh;\n\
    float acc = 0.0f;\n\
    for (uint l = lid; l < kv_lora; l += tcnt) acc += w[wbase + (ulong)l * s_l] * lat[l];\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[((ulong)hh * out_stride + out_base + t) * out_dim + o] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_absorb library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_absorb", None)
            .map_err(|e| anyhow::anyhow!("glm_absorb function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_absorb pipeline build failed: {}", e))?;
        let _ = self.glm_absorb_pipeline.set(pso);
        Ok(self.glm_absorb_pipeline.get().unwrap())
    }

    /// Q8_0 variant of the absorb kernel: `w` is k_b/v_b in Q8_0 (34 B/32 w), read
    /// + dequanted ON-DEVICE (no f32 cache). Same index math as glm_absorb — flat
    /// weight index `wbase + l·s_l` → Q8_0 block `idx/32`, element `idx%32`.
    pub(crate) fn ensure_glm_absorb_q8_0_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_absorb_q8_0_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_absorb_q8_0(\n\
        device const uchar *w      [[buffer(0)]],\n\
        device const float *latent [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        constant uint &kv_lora [[buffer(3)]],\n\
        constant uint &out_dim [[buffer(4)]],\n\
        constant uint &n_kv    [[buffer(5)]],\n\
        constant uint &nh      [[buffer(6)]],\n\
        constant uint &s_dd    [[buffer(7)]],\n\
        constant uint &s_l     [[buffer(8)]],\n\
        constant uint &s_hh    [[buffer(9)]],\n\
        constant uint &lat_base   [[buffer(10)]],\n\
        constant uint &out_stride [[buffer(11)]],\n\
        constant uint &out_base   [[buffer(12)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    if (gid >= nh * n_kv * out_dim) return;\n\
    uint o  = gid % out_dim;\n\
    uint tmp= gid / out_dim;\n\
    uint t  = tmp % n_kv;\n\
    uint hh = tmp / n_kv;\n\
    device const float *lat = latent + (ulong)(lat_base + t) * kv_lora;\n\
    ulong wbase = (ulong)o * s_dd + (ulong)hh * s_hh;\n\
    float acc = 0.0f;\n\
    for (uint l = lid; l < kv_lora; l += tcnt) {\n\
        ulong widx = wbase + (ulong)l * s_l;\n\
        ulong blk = widx / 32ul;\n\
        uint within = (uint)(widx % 32ul);\n\
        device const uchar *bp = w + blk * 34ul;\n\
        ushort hb = (ushort)bp[0] | ((ushort)bp[1] << 8);\n\
        float dq = (float)as_type<half>(hb);\n\
        int q = (int)(char)bp[2u + within];\n\
        acc += dq * (float)q * lat[l];\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[((ulong)hh * out_stride + out_base + t) * out_dim + o] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_absorb_q8_0 compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_absorb_q8_0", None)
            .map_err(|e| anyhow::anyhow!("glm_absorb_q8_0 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_absorb_q8_0 pipeline build failed: {}", e))?;
        let _ = self.glm_absorb_q8_0_pipeline.set(pso);
        Ok(self.glm_absorb_q8_0_pipeline.get().unwrap())
    }

    /// elementwise residual add `out[i] = a[i] + b[i]` (one thread/elem).
    pub(crate) fn ensure_glm_vec_add_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_vec_add_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_vec_add(\n\
        device const float *a [[buffer(0)]],\n\
        device const float *b [[buffer(1)]],\n\
        device float       *out [[buffer(2)]],\n\
        constant uint      &n [[buffer(3)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid < n) out[gid] = a[gid] + b[gid];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_vec_add compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_vec_add", None)
            .map_err(|e| anyhow::anyhow!("glm_vec_add lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_vec_add pipeline build failed: {}", e))?;
        let _ = self.glm_vec_add_pipeline.set(pso);
        Ok(self.glm_vec_add_pipeline.get().unwrap())
    }

    /// GPU MoE routing — one threadgroup ports `group_expert_select`: parallel
    /// sigmoid+bias, then thread-0 does the group top-2 masking + top-k expert
    /// selection + normalize + scale. Argmax rounds use strict `>` so ties break to
    /// the lower index (matching Rust's stable descending sort) → SELECTION-identical
    /// to the host. Phase 1 of the GPU-resident MoE (keeps routing off the host).
    pub(crate) fn ensure_glm_group_select_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_group_select_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_group_select(\n\
        device const float *gates      [[buffer(0)]],\n\
        device const float *bias       [[buffer(1)]],\n\
        device int         *out_inds   [[buffer(2)]],\n\
        device float       *out_sel    [[buffer(3)]],\n\
        constant uint      &n          [[buffer(4)]],\n\
        constant uint      &top_k      [[buffer(5)]],\n\
        constant uint      &n_group    [[buffer(6)]],\n\
        constant uint      &topk_group [[buffer(7)]],\n\
        constant float     &scaling    [[buffer(8)]],\n\
        constant uint      &norm       [[buffer(9)]],\n\
        uint lid [[thread_position_in_threadgroup]],\n\
        uint tcnt[[threads_per_threadgroup]]) {\n\
    threadgroup float orig[256];\n\
    threadgroup float scores[256];\n\
    threadgroup uchar taken[256];\n\
    for (uint e=lid; e<n; e+=tcnt) {\n\
        float s = 1.0f/(1.0f+exp(-gates[e]));\n\
        orig[e]=s; scores[e]=s+bias[e]; taken[e]=0;\n\
    }\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    if (lid != 0u) return;\n\
    if (n_group > 1u) {\n\
        uint per = n / n_group;\n\
        float gscore[64];\n\
        for (uint g=0u; g<n_group; g++) {\n\
            float m1=-1e30f, m2=-1e30f;\n\
            for (uint e=g*per; e<g*per+per; e++) {\n\
                float v=scores[e];\n\
                if (v>m1) { m2=m1; m1=v; } else if (v>m2) { m2=v; }\n\
            }\n\
            gscore[g]=m1+m2;\n\
        }\n\
        bool keep[64];\n\
        for (uint g=0u; g<n_group; g++) keep[g]=false;\n\
        for (uint k=0u; k<topk_group; k++) {\n\
            int best=-1; float bv=-1e30f;\n\
            for (uint g=0u; g<n_group; g++)\n\
                if (!keep[g] && gscore[g]>bv) { bv=gscore[g]; best=(int)g; }\n\
            if (best>=0) keep[best]=true;\n\
        }\n\
        for (uint g=0u; g<n_group; g++)\n\
            if (!keep[g]) for (uint e=g*per; e<g*per+per; e++) scores[e]=0.0f;\n\
    }\n\
    float denom=0.0f;\n\
    int li[16]; float lo[16];\n\
    for (uint k=0u; k<top_k; k++) {\n\
        int best=-1; float bv=-1e30f;\n\
        for (uint e=0u; e<n; e++)\n\
            if (taken[e]==0u && scores[e]>bv) { bv=scores[e]; best=(int)e; }\n\
        taken[best]=1u;\n\
        li[k]=best; lo[k]=orig[best]; denom += orig[best];\n\
    }\n\
    for (uint a=1u; a<top_k; a++) {\n\
        int ki=li[a]; float ko=lo[a]; int b=(int)a-1;\n\
        while (b>=0 && li[b]>ki) { li[b+1]=li[b]; lo[b+1]=lo[b]; b--; }\n\
        li[b+1]=ki; lo[b+1]=ko;\n\
    }\n\
    for (uint k=0u; k<top_k; k++) {\n\
        float s=lo[k];\n\
        if (top_k>1u && norm!=0u) s = s/denom;\n\
        out_inds[k]=li[k];\n\
        out_sel[k]=s*scaling;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_group_select compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_group_select", None)
            .map_err(|e| anyhow::anyhow!("glm_group_select lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_group_select pipeline build failed: {}", e))?;
        let _ = self.glm_group_select_pipeline.set(pso);
        Ok(self.glm_group_select_pipeline.get().unwrap())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_group_select_impl(
        &self,
        gates: &[f32],
        e_bias: &[f32],
        top_k: usize,
        n_group: usize,
        topk_group: usize,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let n = gates.len();
        anyhow::ensure!(n <= 256, "glm_group_select: n {n} > 256");
        anyhow::ensure!(
            e_bias.len() == n,
            "glm_group_select: bias {} != {n}",
            e_bias.len()
        );
        anyhow::ensure!(
            top_k > 0 && top_k <= n,
            "glm_group_select: bad top_k {top_k}"
        );
        anyhow::ensure!(n_group <= 64, "glm_group_select: n_group {n_group} > 64");
        let pipeline = self.ensure_glm_group_select_pipeline()?.to_owned();
        let gates_buf = new_input_buffer(&self.device, gates);
        let bias_buf = new_input_buffer(&self.device, e_bias);
        let inds_buf = new_output_buffer::<i32>(&self.device, top_k);
        let sel_buf = new_output_buffer::<f32>(&self.device, top_k);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &gates_buf, 0);
        crate::macos::cc_sb(enc, 1, &bias_buf, 0);
        crate::macos::cc_sb(enc, 2, &inds_buf, 0);
        crate::macos::cc_sb(enc, 3, &sel_buf, 0);
        let (nn, tk, ng, tkg) = (n as u32, top_k as u32, n_group as u32, topk_group as u32);
        let norm: u32 = if norm_topk_prob { 1 } else { 0 };
        enc.set_bytes(4, 4, &nn as *const _ as *const _);
        enc.set_bytes(5, 4, &tk as *const _ as *const _);
        enc.set_bytes(6, 4, &ng as *const _ as *const _);
        enc.set_bytes(7, 4, &tkg as *const _ as *const _);
        enc.set_bytes(8, 4, &routed_scaling_factor as *const _ as *const _);
        enc.set_bytes(9, 4, &norm as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(metal::MTLSize::new(1, 1, 1), metal::MTLSize::new(256, 1, 1));
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_group_select_impl");
        let inds = unsafe { read_buffer::<i32>(&inds_buf, top_k) };
        let sel = unsafe { read_buffer::<f32>(&sel_buf, top_k) };
        Ok((inds, sel))
    }

    /// IQ2_XXS EXPERT-INDEXED matvec: all `n_sel` selected experts in ONE
    /// dispatch over an (n_sel·d_out) grid, reading the FULL expert tensor (no-copy)
    /// at `inds[s]`'s offset. Bit-identical to `n_sel` separate `glm_matvec_iq2_xxs`
    /// (same block-strided inner + reduction). The many threadgroups let the GPU
    /// overlap each expert's weight page-in with the others' compute (the I/O lever).
    pub(crate) fn ensure_glm_matvec_iq2_xxs_id_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq2_xxs_id_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq2_xxs_id(\n\
        device const uchar *w      [[buffer(0)]],\n\
        device const float *x      [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        device const ulong *grid   [[buffer(3)]],\n\
        device const uchar *ksigns [[buffer(4)]],\n\
        device const int   *inds   [[buffer(5)]],\n\
        constant uint      &d_in   [[buffer(6)]],\n\
        constant uint      &d_out  [[buffer(7)]],\n\
        constant uint      &n_sel  [[buffer(8)]],\n\
        constant uint      &x_stride [[buffer(9)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    uint s = gid / d_out;\n\
    if (s >= n_sel) return;\n\
    uint o = gid % d_out;\n\
    uint e = (uint)inds[s];\n\
    device const float *xs = x + (ulong)s * x_stride;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + ((ulong)e*(ulong)d_out + (ulong)o) * (ulong)n_blk * 66ul;\n\
    float acc = 0.0f;\n\
    for (uint b=lid; b<n_blk; b+=tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 66ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        device const uchar *qs = blk + 2;\n\
        uint kbase = b * 256u;\n\
        for (uint ib32=0u; ib32<8u; ib32++) {\n\
            device const uchar *p = qs + ib32*8u;\n\
            uint aux_g = (uint)p[0] | ((uint)p[1]<<8) | ((uint)p[2]<<16) | ((uint)p[3]<<24);\n\
            uint aux_s = (uint)p[4] | ((uint)p[5]<<8) | ((uint)p[6]<<16) | ((uint)p[7]<<24);\n\
            float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;\n\
            for (uint kk=0u; kk<4u; kk++) {\n\
                uint idx = (aux_g >> (8u*kk)) & 0xffu;\n\
                ulong gb = grid[idx];\n\
                uchar signs = ksigns[(aux_s >> (7u*kk)) & 127u];\n\
                uint k = kbase + ib32*32u + kk*8u;\n\
                for (uint i=0u; i<8u; i++) {\n\
                    int gv = (int)(char)((gb >> (8u*i)) & 0xffu);\n\
                    float sg = ((signs >> i) & 1u) ? -1.0f : 1.0f;\n\
                    acc += dl * (float)gv * sg * xs[k + i];\n\
                }\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint sh=tcnt/2u; sh>0u; sh>>=1u) {\n\
        if (lid < sh) scratch[lid] += scratch[lid + sh];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[(ulong)s*d_out + o] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq2_xxs_id compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq2_xxs_id", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq2_xxs_id lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq2_xxs_id pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq2_xxs_id_pipeline.set(pso);
        Ok(self.glm_matvec_iq2_xxs_id_pipeline.get().unwrap())
    }

    /// `full_w` = the whole ffn tensor (n_experts · d_out · n_blk · 66), no-copy.
    /// Returns `[n_sel · d_out]` (expert-slot s at rows `s*d_out .. +d_out`).
    pub(crate) fn glm_matvec_iq2_xxs_id_impl(
        &self,
        full_w: &[u8],
        x: &[f32],
        inds: &[i32],
        d_out: usize,
        x_stride: usize,
    ) -> Result<Vec<f32>> {
        // x_stride 0 = shared x (gate/up); else per-slot (down): x[s·x_stride + k], d_in = x_stride.
        let d_in = if x_stride == 0 { x.len() } else { x_stride };
        anyhow::ensure!(d_in % 256 == 0, "iq2_xxs_id: d_in {d_in} % 256 != 0");
        anyhow::ensure!(d_out > 0 && !inds.is_empty(), "iq2_xxs_id: empty dims");
        let n_blk = d_in / 256;
        let n_sel = inds.len();
        let pipeline = self.ensure_glm_matvec_iq2_xxs_id_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq2xxs_grid_buf();
        let ksigns_buf = self.ensure_glm_iq_ksigns_buf();
        let w_buf = self.cached_q8_0_raw_buffer(full_w);
        let x_buf = new_input_buffer(&self.device, x);
        let inds_buf = new_input_buffer(&self.device, inds);
        let out_buf = new_output_buffer::<f32>(&self.device, n_sel * d_out);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &grid_buf, 0);
        crate::macos::cc_sb(enc, 4, &ksigns_buf, 0);
        crate::macos::cc_sb(enc, 5, &inds_buf, 0);
        let (di, dou, ns, xst) = (d_in as u32, d_out as u32, n_sel as u32, x_stride as u32);
        enc.set_bytes(6, 4, &di as *const _ as *const _);
        enc.set_bytes(7, 4, &dou as *const _ as *const _);
        enc.set_bytes(8, 4, &ns as *const _ as *const _);
        enc.set_bytes(9, 4, &xst as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((n_sel * d_out) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_iq2_xxs_id_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, n_sel * d_out) })
    }

    /// IQ1_S expert-indexed matvec (gate/up twin; 50 B blocks, grid, no
    /// ksigns). Bit-identical to per-expert glm_matvec_iq1_s.
    pub(crate) fn ensure_glm_matvec_iq1_s_id_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq1_s_id_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq1_s_id(\n\
        device const uchar *w     [[buffer(0)]],\n\
        device const float *x     [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        device const ulong *grid  [[buffer(3)]],\n\
        device const int   *inds  [[buffer(4)]],\n\
        constant uint      &d_in  [[buffer(5)]],\n\
        constant uint      &d_out [[buffer(6)]],\n\
        constant uint      &n_sel [[buffer(7)]],\n\
        constant uint      &x_stride [[buffer(8)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    uint s = gid / d_out; if (s >= n_sel) return;\n\
    uint o = gid % d_out; uint e = (uint)inds[s];\n\
    device const float *xs = x + (ulong)s * x_stride;\n\
    const float DELTA = 0.125f;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + ((ulong)e*(ulong)d_out + (ulong)o) * (ulong)n_blk * 50ul;\n\
    float acc = 0.0f;\n\
    for (uint b=lid; b<n_blk; b+=tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 50ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        device const uchar *qs = blk + 2;\n\
        device const uchar *qhp = blk + 34;\n\
        uint kbase = b * 256u;\n\
        for (uint ib=0u; ib<8u; ib++) {\n\
            ushort qh = (ushort)qhp[2u*ib] | ((ushort)qhp[2u*ib+1u] << 8);\n\
            float dl = d * (float)(2u*((qh >> 12) & 7u) + 1u);\n\
            float delta = (qh & 0x8000u) ? -DELTA : DELTA;\n\
            for (uint l=0u; l<4u; l++) {\n\
                uint gi = (uint)qs[4u*ib + l] | ((((uint)qh >> (3u*l)) & 7u) << 8);\n\
                ulong g = grid[gi];\n\
                uint k = kbase + ib*32u + l*8u;\n\
                for (uint j=0u; j<8u; j++) {\n\
                    int gv = (int)(char)((g >> (8u*j)) & 0xffu);\n\
                    acc += dl * ((float)gv + delta) * xs[k + j];\n\
                }\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint sh=tcnt/2u; sh>0u; sh>>=1u) {\n\
        if (lid < sh) scratch[lid] += scratch[lid + sh];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[(ulong)s*d_out + o] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq1_s_id compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq1_s_id", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq1_s_id lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq1_s_id pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq1_s_id_pipeline.set(pso);
        Ok(self.glm_matvec_iq1_s_id_pipeline.get().unwrap())
    }

    /// IQ3_XXS expert-indexed matvec (down twin; 98 B blocks, grid+ksigns).
    /// Bit-identical to per-expert glm_matvec_iq3_xxs.
    pub(crate) fn ensure_glm_matvec_iq3_xxs_id_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_matvec_iq3_xxs_id_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_matvec_iq3_xxs_id(\n\
        device const uchar *w      [[buffer(0)]],\n\
        device const float *x      [[buffer(1)]],\n\
        device float       *out    [[buffer(2)]],\n\
        device const uint  *grid   [[buffer(3)]],\n\
        device const uchar *ksigns [[buffer(4)]],\n\
        device const int   *inds   [[buffer(5)]],\n\
        constant uint      &d_in   [[buffer(6)]],\n\
        constant uint      &d_out  [[buffer(7)]],\n\
        constant uint      &n_sel  [[buffer(8)]],\n\
        constant uint      &x_stride [[buffer(9)]],\n\
        uint  gid [[threadgroup_position_in_grid]],\n\
        uint  lid [[thread_position_in_threadgroup]],\n\
        uint  tcnt[[threads_per_threadgroup]]) {\n\
    uint s = gid / d_out; if (s >= n_sel) return;\n\
    uint o = gid % d_out; uint e = (uint)inds[s];\n\
    device const float *xs = x + (ulong)s * x_stride;\n\
    uint n_blk = d_in / 256u;\n\
    device const uchar *wr = w + ((ulong)e*(ulong)d_out + (ulong)o) * (ulong)n_blk * 98ul;\n\
    float acc = 0.0f;\n\
    for (uint b=lid; b<n_blk; b+=tcnt) {\n\
        device const uchar *blk = wr + (ulong)b * 98ul;\n\
        ushort hb = (ushort)blk[0] | ((ushort)blk[1] << 8);\n\
        float d = (float)as_type<half>(hb);\n\
        device const uchar *qs  = blk + 2;\n\
        device const uchar *sas = blk + 66;\n\
        uint kbase = b * 256u;\n\
        for (uint ib32=0u; ib32<8u; ib32++) {\n\
            device const uchar *sp = sas + 4u*ib32;\n\
            uint aux32 = (uint)sp[0] | ((uint)sp[1]<<8) | ((uint)sp[2]<<16) | ((uint)sp[3]<<24);\n\
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;\n\
            for (uint l=0u; l<4u; l++) {\n\
                uchar signs = ksigns[(aux32 >> (7u*l)) & 127u];\n\
                uint g1 = grid[qs[8u*ib32 + 2u*l]];\n\
                uint g2 = grid[qs[8u*ib32 + 2u*l + 1u]];\n\
                uint k = kbase + ib32*32u + l*8u;\n\
                for (uint j=0u; j<4u; j++) {\n\
                    int gv = (int)(char)((g1 >> (8u*j)) & 0xffu);\n\
                    float sg = ((signs >> j) & 1u) ? -1.0f : 1.0f;\n\
                    acc += db * (float)gv * sg * xs[k + j];\n\
                }\n\
                for (uint j=0u; j<4u; j++) {\n\
                    int gv = (int)(char)((g2 >> (8u*j)) & 0xffu);\n\
                    float sg = ((signs >> (j+4u)) & 1u) ? -1.0f : 1.0f;\n\
                    acc += db * (float)gv * sg * xs[k + 4u + j];\n\
                }\n\
            }\n\
        }\n\
    }\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = acc;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint sh=tcnt/2u; sh>0u; sh>>=1u) {\n\
        if (lid < sh) scratch[lid] += scratch[lid + sh];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    if (lid == 0u) out[(ulong)s*d_out + o] = scratch[0];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq3_xxs_id compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_matvec_iq3_xxs_id", None)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq3_xxs_id lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_matvec_iq3_xxs_id pipeline build failed: {}", e))?;
        let _ = self.glm_matvec_iq3_xxs_id_pipeline.set(pso);
        Ok(self.glm_matvec_iq3_xxs_id_pipeline.get().unwrap())
    }

    /// IQ1_S indexed impl (grid, no ksigns; inds at buffer 4).
    pub(crate) fn glm_matvec_iq1_s_id_impl(
        &self,
        full_w: &[u8],
        x: &[f32],
        inds: &[i32],
        d_out: usize,
        x_stride: usize,
    ) -> Result<Vec<f32>> {
        let d_in = if x_stride == 0 { x.len() } else { x_stride };
        anyhow::ensure!(
            d_in % 256 == 0 && d_out > 0 && !inds.is_empty(),
            "iq1_s_id: dims"
        );
        let (n_blk, n_sel) = (d_in / 256, inds.len());
        let pipeline = self.ensure_glm_matvec_iq1_s_id_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq1s_grid_buf();
        let w_buf = self.cached_q8_0_raw_buffer(full_w);
        let x_buf = new_input_buffer(&self.device, x);
        let inds_buf = new_input_buffer(&self.device, inds);
        let out_buf = new_output_buffer::<f32>(&self.device, n_sel * d_out);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &grid_buf, 0);
        crate::macos::cc_sb(enc, 4, &inds_buf, 0);
        let (di, dou, ns, xst) = (d_in as u32, d_out as u32, n_sel as u32, x_stride as u32);
        enc.set_bytes(5, 4, &di as *const _ as *const _);
        enc.set_bytes(6, 4, &dou as *const _ as *const _);
        enc.set_bytes(7, 4, &ns as *const _ as *const _);
        enc.set_bytes(8, 4, &xst as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((n_sel * d_out) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_iq1_s_id_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, n_sel * d_out) })
    }

    /// IQ3_XXS indexed impl (grid+ksigns; inds at buffer 5).
    pub(crate) fn glm_matvec_iq3_xxs_id_impl(
        &self,
        full_w: &[u8],
        x: &[f32],
        inds: &[i32],
        d_out: usize,
        x_stride: usize,
    ) -> Result<Vec<f32>> {
        let d_in = if x_stride == 0 { x.len() } else { x_stride };
        anyhow::ensure!(
            d_in % 256 == 0 && d_out > 0 && !inds.is_empty(),
            "iq3_xxs_id: dims"
        );
        let (n_blk, n_sel) = (d_in / 256, inds.len());
        let pipeline = self.ensure_glm_matvec_iq3_xxs_id_pipeline()?.to_owned();
        let grid_buf = self.ensure_glm_iq3xxs_grid_buf();
        let ksigns_buf = self.ensure_glm_iq_ksigns_buf();
        let w_buf = self.cached_q8_0_raw_buffer(full_w);
        let x_buf = new_input_buffer(&self.device, x);
        let inds_buf = new_input_buffer(&self.device, inds);
        let out_buf = new_output_buffer::<f32>(&self.device, n_sel * d_out);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < n_blk as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &x_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &grid_buf, 0);
        crate::macos::cc_sb(enc, 4, &ksigns_buf, 0);
        crate::macos::cc_sb(enc, 5, &inds_buf, 0);
        let (di, dou, ns, xst) = (d_in as u32, d_out as u32, n_sel as u32, x_stride as u32);
        enc.set_bytes(6, 4, &di as *const _ as *const _);
        enc.set_bytes(7, 4, &dou as *const _ as *const _);
        enc.set_bytes(8, 4, &ns as *const _ as *const _);
        enc.set_bytes(9, 4, &xst as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((n_sel * d_out) as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_matvec_iq3_xxs_id_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, n_sel * d_out) })
    }

    /// MoE scatter: `out[j] = Σ_s sel[s]·downs[s·hidden + j]`, summed over
    /// the expert slots in order (feed inds/downs sorted ascending-e to match the
    /// host `needed`-set accumulation order). One thread per hidden element.
    pub(crate) fn ensure_glm_moe_scatter_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_moe_scatter_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_moe_scatter(\n\
        device const float *downs [[buffer(0)]],\n\
        device const float *sel   [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &n_sel [[buffer(3)]],\n\
        constant uint      &hidden[[buffer(4)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= hidden) return;\n\
    float acc = 0.0f;\n\
    for (uint s=0u; s<n_sel; s++) acc += sel[s] * downs[(ulong)s*hidden + gid];\n\
    out[gid] = acc;\n\
}\n";
        // Default fast-math: the reference host `a += b*c` contracts to fma on aarch64
        // too, so neither setting is bit-identical — this op lives in the relaxed regime
        // (matches to ~1e-7, argmax-stable). Keep default for speed.
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_moe_scatter compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_moe_scatter", None)
            .map_err(|e| anyhow::anyhow!("glm_moe_scatter lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_moe_scatter pipeline build failed: {}", e))?;
        let _ = self.glm_moe_scatter_pipeline.set(pso);
        Ok(self.glm_moe_scatter_pipeline.get().unwrap())
    }

    pub(crate) fn glm_moe_scatter_impl(
        &self,
        downs: &[f32],
        sel: &[f32],
        hidden: usize,
    ) -> Result<Vec<f32>> {
        let n_sel = sel.len();
        anyhow::ensure!(
            downs.len() == n_sel * hidden && hidden > 0 && n_sel > 0,
            "glm_moe_scatter: downs {} != {n_sel}*{hidden}",
            downs.len()
        );
        let pipeline = self.ensure_glm_moe_scatter_pipeline()?.to_owned();
        let downs_buf = new_input_buffer(&self.device, downs);
        let sel_buf = new_input_buffer(&self.device, sel);
        let out_buf = new_output_buffer::<f32>(&self.device, hidden);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &downs_buf, 0);
        crate::macos::cc_sb(enc, 1, &sel_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let (ns, h) = (n_sel as u32, hidden as u32);
        enc.set_bytes(3, 4, &ns as *const _ as *const _);
        enc.set_bytes(4, 4, &h as *const _ as *const _);
        let groups = (hidden as u64 + 255) / 256;
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(groups, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_moe_scatter_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, hidden) })
    }

    /// elementwise `act[i] = silu(gate[i])·up[i]` = `(g/(1+exp(-g)))·u`,
    /// matching CPU `glm5_ref::silu(g)*u`. NOT bit-identical (Metal exp); relaxed.
    pub(crate) fn ensure_glm_silu_mul_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_silu_mul_pipeline.get() {
            return Ok(p);
        }
        // DS4_GROUT_SILU=1 swaps in the kernel mlir_to_msl GENERATED from Grout's
        // silu_mul_vec_f16, carried across by cutile_bridge. Not a hand-copied body:
        // the expression is composed from the op chain in the MLIR, so changing an op
        // upstream changes this text. Same kernel name, same 4-buffer ABI, same
        // dispatch as the hand-written version below, so the A/B isolates the body.
        //
        // Indexing differs in spelling only: the generated kernel derives its global id
        // from (threadgroup_position, thread_position, threads_per_threadgroup) rather
        // than taking a flat thread_position_in_grid. Both cover the same lanes under
        // the (n+255)/256 x 256 dispatch in encode_glm_silu_mul.
        let src = if std::env::var("DS4_GROUT_SILU").as_deref() == Ok("1") {
            "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_silu_mul(\n\
    device const  float* p0 [[ buffer(0) ]],\n\
    device const  float* p1 [[ buffer(1) ]],\n\
    device  float* p2 [[ buffer(2) ]],\n\
    constant uint& num_elements [[ buffer(3) ]],\n\
    uint tid   [[ thread_position_in_threadgroup ]],\n\
    uint row   [[ threadgroup_position_in_grid ]],\n\
    uint tcount [[ threads_per_threadgroup ]]\n\
)\n\
{\n\
    uint gid = row * tcount + tid;\n\
    if (gid < num_elements) {\n\
        float v = p0[gid];\n\
        p2[gid] = ((v / (1.0f + exp((-v)))) * p1[gid]);\n\
    }\n\
}\n"
        } else {
            "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_silu_mul(\n\
        device const float *g   [[buffer(0)]],\n\
        device const float *u   [[buffer(1)]],\n\
        device float       *out [[buffer(2)]],\n\
        constant uint      &n   [[buffer(3)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= n) return;\n\
    float x = g[gid];\n\
    out[gid] = (x / (1.0f + exp(-x))) * u[gid];\n\
}\n"
        };
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_silu_mul compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_silu_mul", None)
            .map_err(|e| anyhow::anyhow!("glm_silu_mul lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_silu_mul pipeline build failed: {}", e))?;
        let _ = self.glm_silu_mul_pipeline.set(pso);
        Ok(self.glm_silu_mul_pipeline.get().unwrap())
    }

    pub(crate) fn glm_silu_mul_impl(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        let n = gate.len();
        anyhow::ensure!(
            up.len() == n && n > 0,
            "glm_silu_mul: gate {n} != up {}",
            up.len()
        );
        let pipeline = self.ensure_glm_silu_mul_pipeline()?.to_owned();
        let g_buf = new_input_buffer(&self.device, gate);
        let u_buf = new_input_buffer(&self.device, up);
        let out_buf = new_output_buffer::<f32>(&self.device, n);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &g_buf, 0);
        crate::macos::cc_sb(enc, 1, &u_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let nn = n as u32;
        enc.set_bytes(3, 4, &nn as *const _ as *const _);
        let groups = (n as u64 + 255) / 256;
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(groups, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_silu_mul_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, n) })
    }

    /// FUSED IQ1_S pair_swiglu: gate+up+silu·up·route for all n_active
    /// experts in ONE dispatch, ported from antirez's iq2_xxs SIMD-group kernel
    /// (simd_sum reduce + N_R0 register-blocked rows + fused gate/up) with the IQ1_S
    /// dequant inner loop (per-subblock scale dl=d·(2·((qh>>12)&7)+1), delta from
    /// bit15, grid = iq1s_grid[qs|((qh>>3l&7)<<8)]). Grid read from device (2048
    /// entries too big for shmem). Byte-offset block access (no struct padding).
    pub(crate) fn ensure_glm_pair_swiglu_iq1_s_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_pair_swiglu_iq1_s_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define NSG 2\n\
#define N_R0 4\n\
kernel void ds4_kernel_glm_pair_swiglu_iq1_s(\n\
        device const uchar *gate    [[buffer(0)]],\n\
        device const uchar *up      [[buffer(1)]],\n\
        device const float *x       [[buffer(2)]],\n\
        device float       *mid     [[buffer(3)]],\n\
        device const int   *ids     [[buffer(4)]],\n\
        device const float *weights [[buffer(5)]],\n\
        device const ulong *grid    [[buffer(6)]],\n\
        constant uint      &d_in    [[buffer(7)]],\n\
        constant uint      &d_ffn   [[buffer(8)]],\n\
        constant uint      &n_active[[buffer(9)]],\n\
        uint3  tgpig[[threadgroup_position_in_grid]],\n\
        ushort tiisg[[thread_index_in_simdgroup]],\n\
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {\n\
    const int idx = (int)tgpig.z;\n\
    if (idx >= (int)n_active) return;\n\
    const int e = ids[idx];\n\
    const uint nb = d_in / 256u;             /* 256-blocks per row */\n\
    const uint nb32 = nb * 8u;               /* 32-weight subblocks per row */\n\
    const uint nb01 = nb * 50u;              /* bytes per row (iq1_s block=50) */\n\
    const ulong nb02 = (ulong)nb01 * d_ffn;  /* bytes per expert */\n\
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * N_R0;\n\
    device const uchar *xg = gate + (ulong)e*nb02 + (ulong)first_row*nb01;\n\
    device const uchar *xu = up   + (ulong)e*nb02 + (ulong)first_row*nb01;\n\
    const float DELTA = 0.125f;\n\
    float yl[32];\n\
    float sumg[N_R0] = {0.f};\n\
    float sumu[N_R0] = {0.f};\n\
    float cg[N_R0] = {0.f};\n\
    float cu[N_R0] = {0.f};\n\
    const uint ix = tiisg;\n\
    device const float *y4 = x + 32u*ix;\n\
    for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {\n\
        for (short i=0;i<32;i++) yl[i] = y4[i];\n\
        const uint ibl = ib32 / 8u;\n\
        const uint ib  = ib32 % 8u;\n\
        for (short row=0; row<N_R0; row++) {\n\
            device const uchar *bg = xg + (ulong)row*nb01 + (ulong)ibl*50ul;\n\
            device const uchar *bu = xu + (ulong)row*nb01 + (ulong)ibl*50ul;\n\
            const float dg = (float)as_type<half>(ushort((ushort)bg[0] | ((ushort)bg[1]<<8)));\n\
            const float du = (float)as_type<half>(ushort((ushort)bu[0] | ((ushort)bu[1]<<8)));\n\
            device const uchar *qsg = bg + 2;\n\
            device const uchar *qsu = bu + 2;\n\
            device const uchar *qhg = bg + 34;\n\
            device const uchar *qhu = bu + 34;\n\
            const ushort qhgv = (ushort)qhg[2*ib] | ((ushort)qhg[2*ib+1]<<8);\n\
            const ushort qhuv = (ushort)qhu[2*ib] | ((ushort)qhu[2*ib+1]<<8);\n\
            const float dlg = dg * (float)(2u*((qhgv>>12)&7u)+1u);\n\
            const float dlu = du * (float)(2u*((qhuv>>12)&7u)+1u);\n\
            const float deltag = (qhgv & 0x8000u) ? -DELTA : DELTA;\n\
            const float deltau = (qhuv & 0x8000u) ? -DELTA : DELTA;\n\
            float sg=0.f, su=0.f;\n\
            for (short l=0;l<4;l++) {\n\
                const uint gig = (uint)qsg[4*ib+l] | ((((uint)qhgv >> (3u*l)) & 7u) << 8);\n\
                const uint giu = (uint)qsu[4*ib+l] | ((((uint)qhuv >> (3u*l)) & 7u) << 8);\n\
                const ulong gg = grid[gig];\n\
                const ulong gu = grid[giu];\n\
                for (short j=0;j<8;j++) {\n\
                    const float v = yl[8*l+j];\n\
                    sg += v * ((float)(char)((gg >> (8u*j)) & 0xffu) + deltag);\n\
                    su += v * ((float)(char)((gu >> (8u*j)) & 0xffu) + deltau);\n\
                }\n\
            }\n\
            { const float tg=dlg*sg; const float yg=tg-cg[row]; const float bg2=sumg[row]+yg; cg[row]=(bg2-sumg[row])-yg; sumg[row]=bg2; }\n\
            { const float tu=dlu*su; const float yu=tu-cu[row]; const float bu2=sumu[row]+yu; cu[row]=(bu2-sumu[row])-yu; sumu[row]=bu2; }\n\
        }\n\
        y4 += 32u*32u;\n\
    }\n\
    const float route_weight = weights[idx];\n\
    for (int row=0; row<N_R0 && first_row+row < (int)d_ffn; row++) {\n\
        const float sg = simd_sum(sumg[row]);\n\
        const float su = simd_sum(sumu[row]);\n\
        if (tiisg == 0) {\n\
            const float silu = sg / (1.0f + exp(-sg));\n\
            mid[(ulong)idx*d_ffn + (uint)(first_row+row)] = silu * su * route_weight;\n\
        }\n\
    }\n\
}\n";
        let mut options = metal::CompileOptions::new();
        options.set_fast_math_enabled(false); // preserve Kahan compensation in the IQ1_S reduction
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_pair_swiglu_iq1_s compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_pair_swiglu_iq1_s", None)
            .map_err(|e| anyhow::anyhow!("glm_pair_swiglu_iq1_s lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_pair_swiglu_iq1_s pipeline build failed: {}", e))?;
        let _ = self.glm_pair_swiglu_iq1_s_pipeline.set(pso);
        Ok(self.glm_pair_swiglu_iq1_s_pipeline.get().unwrap())
    }

    /// Drive the IQ1_S pair_swiglu over no-copy compact gate/up (n_active experts).
    /// Returns `mid [n_active·d_ffn]` = silu(gate·x)·(up·x)·weight per expert.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_pair_swiglu_iq1_s_impl(
        &self,
        gate: &[u8],
        up: &[u8],
        x: &[f32],
        ids: &[i32],
        weights: &[f32],
        n_active: usize,
        d_in: usize,
        d_ffn: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(d_in % 256 == 0 && x.len() == d_in, "iq1_s pair: dims");
        anyhow::ensure!(
            ids.len() == n_active && weights.len() == n_active,
            "iq1_s pair: ids/weights"
        );
        let pipeline = self.ensure_glm_pair_swiglu_iq1_s_pipeline()?.to_owned();
        let grid = self.ensure_glm_iq1s_grid_buf();
        let gbuf = self.cached_q8_0_raw_buffer(gate);
        let ubuf = self.cached_q8_0_raw_buffer(up);
        let x_buf = new_input_buffer(&self.device, x);
        let mid_buf = new_output_buffer::<f32>(&self.device, n_active * d_ffn);
        let ids_buf = new_input_buffer(&self.device, ids);
        let w_buf = new_input_buffer(&self.device, weights);
        let nsg: u64 = 2;
        let n_r0: u64 = 4;
        let n_row_tg = (d_ffn as u64 + nsg * n_r0 - 1) / (nsg * n_r0);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &gbuf, 0);
        crate::macos::cc_sb(enc, 1, &ubuf, 0);
        crate::macos::cc_sb(enc, 2, &x_buf, 0);
        crate::macos::cc_sb(enc, 3, &mid_buf, 0);
        crate::macos::cc_sb(enc, 4, &ids_buf, 0);
        crate::macos::cc_sb(enc, 5, &w_buf, 0);
        crate::macos::cc_sb(enc, 6, &grid, 0);
        let (di, df, na) = (d_in as u32, d_ffn as u32, n_active as u32);
        enc.set_bytes(7, 4, &di as *const _ as *const _);
        enc.set_bytes(8, 4, &df as *const _ as *const _);
        enc.set_bytes(9, 4, &na as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_row_tg, 1, n_active as u64),
            metal::MTLSize::new(32, nsg, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_pair_swiglu_iq1_s_impl");
        Ok(unsafe { read_buffer::<f32>(&mid_buf, n_active * d_ffn) })
    }

    /// FUSED IQ3_XXS down+sum8: all n_active experts' down matvec
    /// (down_e·mid_e) SUMMED across experts in ONE dispatch (ported from antirez
    /// sum6: expert loop inside, per-expert activation, simd_sum → out). No route
    /// weight (baked into mid by pair_swiglu). grid(u32)+ksigns from device buffers.
    pub(crate) fn ensure_glm_down_sum_iq3_xxs_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_down_sum_iq3_xxs_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define NSG 2\n\
#define N_R0 4\n\
kernel void ds4_kernel_glm_down_sum_iq3_xxs(\n\
        device const uchar *down    [[buffer(0)]],\n\
        device const float *mid     [[buffer(1)]],\n\
        device float       *out     [[buffer(2)]],\n\
        device const int   *ids     [[buffer(3)]],\n\
        device const uint  *grid    [[buffer(4)]],\n\
        device const uchar *ksigns  [[buffer(5)]],\n\
        constant uint      &d_ffn   [[buffer(6)]],\n\
        constant uint      &hidden  [[buffer(7)]],\n\
        constant uint      &n_active[[buffer(8)]],\n\
        uint3  tgpig[[threadgroup_position_in_grid]],\n\
        ushort tiisg[[thread_index_in_simdgroup]],\n\
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {\n\
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * N_R0;\n\
    const uint nb = d_ffn / 256u;\n\
    const uint nb32 = nb * 8u;\n\
    const uint nb01 = nb * 98u;\n\
    const ulong nb02 = (ulong)nb01 * hidden;\n\
    float sumf[N_R0] = {0.f};\n\
    const uint ix = tiisg;\n\
    for (uint es = 0u; es < n_active; es++) {\n\
        const int e = ids[es];\n\
        device const uchar *xe = down + (ulong)e*nb02 + (ulong)first_row*nb01;\n\
        device const float *y4 = mid + (ulong)es*d_ffn + 32u*ix;\n\
        for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {\n\
            float yl[32];\n\
            for (short i=0;i<32;i++) yl[i]=y4[i];\n\
            const uint ibl = ib32/8u;\n\
            const uint ib  = ib32%8u;\n\
            for (short row=0; row<N_R0; row++) {\n\
                device const uchar *blk = xe + (ulong)row*nb01 + (ulong)ibl*98ul;\n\
                const float dsc = (float)as_type<half>(ushort((ushort)blk[0] | ((ushort)blk[1]<<8)));\n\
                device const uchar *qs = blk + 2 + 8u*ib;\n\
                device const uchar *sas = blk + 66 + 4u*ib;\n\
                const uint aux32 = (uint)sas[0] | ((uint)sas[1]<<8) | ((uint)sas[2]<<16) | ((uint)sas[3]<<24);\n\
                const float db = dsc * (0.5f + (float)(aux32>>28)) * 0.5f;\n\
                float s = 0.f;\n\
                for (short l=0;l<4;l++) {\n\
                    const uchar signs = ksigns[(aux32 >> (7u*l)) & 127u];\n\
                    const uint g1 = grid[qs[2*l]];\n\
                    const uint g2 = grid[qs[2*l+1]];\n\
                    for (short j=0;j<4;j++) {\n\
                        const int gv = (int)(char)((g1 >> (8u*j)) & 0xffu);\n\
                        const float sg = ((signs >> j) & 1u) ? -1.f : 1.f;\n\
                        s += db * (float)gv * sg * yl[8*l+j];\n\
                    }\n\
                    for (short j=0;j<4;j++) {\n\
                        const int gv = (int)(char)((g2 >> (8u*j)) & 0xffu);\n\
                        const float sg = ((signs >> (j+4u)) & 1u) ? -1.f : 1.f;\n\
                        s += db * (float)gv * sg * yl[8*l+4+j];\n\
                    }\n\
                }\n\
                sumf[row] += s;\n\
            }\n\
            y4 += 32u*32u;\n\
        }\n\
    }\n\
    for (int row=0; row<N_R0 && first_row+row < (int)hidden; row++) {\n\
        const float r = simd_sum(sumf[row]);\n\
        if (tiisg == 0) out[first_row+row] = r;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_down_sum_iq3_xxs compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_down_sum_iq3_xxs", None)
            .map_err(|e| anyhow::anyhow!("glm_down_sum_iq3_xxs lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_down_sum_iq3_xxs pipeline build failed: {}", e))?;
        let _ = self.glm_down_sum_iq3_xxs_pipeline.set(pso);
        Ok(self.glm_down_sum_iq3_xxs_pipeline.get().unwrap())
    }

    /// Drive the IQ3_XXS down+sum8 over no-copy compact down weights + per-expert mid.
    /// `mid` = [n_active·d_ffn] (per-expert activations). Returns `out [hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_down_sum_iq3_xxs_impl(
        &self,
        down: &[u8],
        mid: &[f32],
        ids: &[i32],
        n_active: usize,
        d_ffn: usize,
        hidden: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            d_ffn % 256 == 0 && mid.len() == n_active * d_ffn,
            "down_sum: dims"
        );
        anyhow::ensure!(ids.len() == n_active, "down_sum: ids");
        let pipeline = self.ensure_glm_down_sum_iq3_xxs_pipeline()?.to_owned();
        let grid = self.ensure_glm_iq3xxs_grid_buf();
        let ksigns = self.ensure_glm_iq_ksigns_buf();
        let dbuf = self.cached_q8_0_raw_buffer(down);
        let mid_buf = new_input_buffer(&self.device, mid);
        let out_buf = new_output_buffer::<f32>(&self.device, hidden);
        let ids_buf = new_input_buffer(&self.device, ids);
        let (nsg, n_r0): (u64, u64) = (2, 4);
        let n_row_tg = (hidden as u64 + nsg * n_r0 - 1) / (nsg * n_r0);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &dbuf, 0);
        crate::macos::cc_sb(enc, 1, &mid_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &ids_buf, 0);
        crate::macos::cc_sb(enc, 4, &grid, 0);
        crate::macos::cc_sb(enc, 5, &ksigns, 0);
        let (df, hd, na) = (d_ffn as u32, hidden as u32, n_active as u32);
        enc.set_bytes(6, 4, &df as *const _ as *const _);
        enc.set_bytes(7, 4, &hd as *const _ as *const _);
        enc.set_bytes(8, 4, &na as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_row_tg, 1, 1),
            metal::MTLSize::new(32, nsg, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_down_sum_iq3_xxs_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, hidden) })
    }

    /// IQ1_S pair_swiglu reading the RESIDENT slot buffers (no per-step copy),
    /// indexed by `slots`. Same kernel as `_impl`; only the weight source differs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_pair_swiglu_iq1_s_buf(
        &self,
        gate_buf: &metal::Buffer,
        up_buf: &metal::Buffer,
        x: &[f32],
        slots: &[i32],
        weights: &[f32],
        n_active: usize,
        d_in: usize,
        d_ffn: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self.ensure_glm_pair_swiglu_iq1_s_pipeline()?.to_owned();
        let grid = self.ensure_glm_iq1s_grid_buf();
        let x_buf = new_input_buffer(&self.device, x);
        let mid_buf = new_output_buffer::<f32>(&self.device, n_active * d_ffn);
        let ids_buf = new_input_buffer(&self.device, slots);
        let w_buf = new_input_buffer(&self.device, weights);
        let (nsg, n_r0): (u64, u64) = (2, 4);
        let n_row_tg = (d_ffn as u64 + nsg * n_r0 - 1) / (nsg * n_r0);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, gate_buf, 0);
        crate::macos::cc_sb(enc, 1, up_buf, 0);
        crate::macos::cc_sb(enc, 2, &x_buf, 0);
        crate::macos::cc_sb(enc, 3, &mid_buf, 0);
        crate::macos::cc_sb(enc, 4, &ids_buf, 0);
        crate::macos::cc_sb(enc, 5, &w_buf, 0);
        crate::macos::cc_sb(enc, 6, &grid, 0);
        let (di, df, na) = (d_in as u32, d_ffn as u32, n_active as u32);
        enc.set_bytes(7, 4, &di as *const _ as *const _);
        enc.set_bytes(8, 4, &df as *const _ as *const _);
        enc.set_bytes(9, 4, &na as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_row_tg, 1, n_active as u64),
            metal::MTLSize::new(32, nsg, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_pair_swiglu_iq1_s_buf");
        Ok(unsafe { read_buffer::<f32>(&mid_buf, n_active * d_ffn) })
    }

    /// IQ3_XXS down+sum8 reading the RESIDENT down slot buffer indexed by `slots`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_down_sum_iq3_xxs_buf(
        &self,
        down_buf: &metal::Buffer,
        mid: &[f32],
        slots: &[i32],
        n_active: usize,
        d_ffn: usize,
        hidden: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self.ensure_glm_down_sum_iq3_xxs_pipeline()?.to_owned();
        let grid = self.ensure_glm_iq3xxs_grid_buf();
        let ksigns = self.ensure_glm_iq_ksigns_buf();
        let mid_buf = new_input_buffer(&self.device, mid);
        let out_buf = new_output_buffer::<f32>(&self.device, hidden);
        let ids_buf = new_input_buffer(&self.device, slots);
        let (nsg, n_r0): (u64, u64) = (2, 4);
        let n_row_tg = (hidden as u64 + nsg * n_r0 - 1) / (nsg * n_r0);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, down_buf, 0);
        crate::macos::cc_sb(enc, 1, &mid_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &ids_buf, 0);
        crate::macos::cc_sb(enc, 4, &grid, 0);
        crate::macos::cc_sb(enc, 5, &ksigns, 0);
        let (df, hd, na) = (d_ffn as u32, hidden as u32, n_active as u32);
        enc.set_bytes(6, 4, &df as *const _ as *const _);
        enc.set_bytes(7, 4, &hd as *const _ as *const _);
        enc.set_bytes(8, 4, &na as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_row_tg, 1, 1),
            metal::MTLSize::new(32, nsg, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_down_sum_iq3_xxs_buf");
        Ok(unsafe { read_buffer::<f32>(&out_buf, hidden) })
    }

    /// IQ1_S pair_swiglu reading each expert via its gpuAddress (a small
    /// no-copy ptr-cached buffer, like the baseline; no big buffer → no thrash). `gate`/
    /// `up` = per-expert byte slices (the mmap slices); each is wrapped no-copy + made
    /// resident (use_resource) and its address passed in the addr array. Kernel indexes
    /// expert `idx` = tgpig.z directly (no e·nb02 — the address IS the expert base).
    pub(crate) fn ensure_glm_pair_swiglu_iq1_s_addr_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_pair_swiglu_iq1_s_addr_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define NSG 2\n\
#define N_R0 4\n\
kernel void ds4_kernel_glm_pair_swiglu_iq1_s_addr(\n\
        device const ulong *gate_addrs [[buffer(0)]],\n\
        device const ulong *up_addrs   [[buffer(1)]],\n\
        device const float *x          [[buffer(2)]],\n\
        device float       *mid        [[buffer(3)]],\n\
        device const float *weights    [[buffer(4)]],\n\
        device const ulong *grid       [[buffer(5)]],\n\
        constant uint      &d_in       [[buffer(6)]],\n\
        constant uint      &d_ffn      [[buffer(7)]],\n\
        constant uint      &n_active   [[buffer(8)]],\n\
        uint3  tgpig[[threadgroup_position_in_grid]],\n\
        ushort tiisg[[thread_index_in_simdgroup]],\n\
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {\n\
    const int idx = (int)tgpig.z;\n\
    if (idx >= (int)n_active) return;\n\
    const uint nb = d_in / 256u;\n\
    const uint nb32 = nb * 8u;\n\
    const uint nb01 = nb * 50u;\n\
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * N_R0;\n\
    device const uchar *xg = (device const uchar*)(gate_addrs[idx]) + (ulong)first_row*nb01;\n\
    device const uchar *xu = (device const uchar*)(up_addrs[idx]) + (ulong)first_row*nb01;\n\
    const float DELTA = 0.125f;\n\
    float yl[32];\n\
    float sumg[N_R0] = {0.f};\n\
    float sumu[N_R0] = {0.f};\n\
    float cg[N_R0] = {0.f};\n\
    float cu[N_R0] = {0.f};\n\
    const uint ix = tiisg;\n\
    device const float *y4 = x + 32u*ix;\n\
    for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {\n\
        for (short i=0;i<32;i++) yl[i] = y4[i];\n\
        const uint ibl = ib32 / 8u;\n\
        const uint ib  = ib32 % 8u;\n\
        for (short row=0; row<N_R0; row++) {\n\
            device const uchar *bg = xg + (ulong)row*nb01 + (ulong)ibl*50ul;\n\
            device const uchar *bu = xu + (ulong)row*nb01 + (ulong)ibl*50ul;\n\
            const float dg = (float)as_type<half>(ushort((ushort)bg[0] | ((ushort)bg[1]<<8)));\n\
            const float du = (float)as_type<half>(ushort((ushort)bu[0] | ((ushort)bu[1]<<8)));\n\
            device const uchar *qsg = bg + 2;\n\
            device const uchar *qsu = bu + 2;\n\
            device const uchar *qhg = bg + 34;\n\
            device const uchar *qhu = bu + 34;\n\
            const ushort qhgv = (ushort)qhg[2*ib] | ((ushort)qhg[2*ib+1]<<8);\n\
            const ushort qhuv = (ushort)qhu[2*ib] | ((ushort)qhu[2*ib+1]<<8);\n\
            const float dlg = dg * (float)(2u*((qhgv>>12)&7u)+1u);\n\
            const float dlu = du * (float)(2u*((qhuv>>12)&7u)+1u);\n\
            const float deltag = (qhgv & 0x8000u) ? -DELTA : DELTA;\n\
            const float deltau = (qhuv & 0x8000u) ? -DELTA : DELTA;\n\
            float sg=0.f, su=0.f;\n\
            for (short l=0;l<4;l++) {\n\
                const uint gig = (uint)qsg[4*ib+l] | ((((uint)qhgv >> (3u*l)) & 7u) << 8);\n\
                const uint giu = (uint)qsu[4*ib+l] | ((((uint)qhuv >> (3u*l)) & 7u) << 8);\n\
                const ulong gg = grid[gig];\n\
                const ulong gu = grid[giu];\n\
                for (short j=0;j<8;j++) {\n\
                    const float v = yl[8*l+j];\n\
                    sg += v * ((float)(char)((gg >> (8u*j)) & 0xffu) + deltag);\n\
                    su += v * ((float)(char)((gu >> (8u*j)) & 0xffu) + deltau);\n\
                }\n\
            }\n\
            { const float tg=dlg*sg; const float yg=tg-cg[row]; const float bg2=sumg[row]+yg; cg[row]=(bg2-sumg[row])-yg; sumg[row]=bg2; }\n\
            { const float tu=dlu*su; const float yu=tu-cu[row]; const float bu2=sumu[row]+yu; cu[row]=(bu2-sumu[row])-yu; sumu[row]=bu2; }\n\
        }\n\
        y4 += 32u*32u;\n\
    }\n\
    const float route_weight = weights[idx];\n\
    for (int row=0; row<N_R0 && first_row+row < (int)d_ffn; row++) {\n\
        const float sg = simd_sum(sumg[row]);\n\
        const float su = simd_sum(sumu[row]);\n\
        if (tiisg == 0) {\n\
            const float silu = sg / (1.0f + exp(-sg));\n\
            mid[(ulong)idx*d_ffn + (uint)(first_row+row)] = silu * su * route_weight;\n\
        }\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("iq1_s_addr compile: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_pair_swiglu_iq1_s_addr", None)
            .map_err(|e| anyhow::anyhow!("iq1_s_addr lookup: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("iq1_s_addr pso: {}", e))?;
        let _ = self.glm_pair_swiglu_iq1_s_addr_pipeline.set(pso);
        Ok(self.glm_pair_swiglu_iq1_s_addr_pipeline.get().unwrap())
    }

    /// ADDR IQ1_S pair_swiglu — antirez design: ONE whole-tensor no-copy buffer per
    /// role (gate/up), addr[i] = tensor.gpuAddress + expert_offset[i]; residency via
    /// LAZY use_resource on the WHOLE tensor (faults only the accessed expert pages —
    /// no copy, no big-buffer thrash, no NaN). `*_off` = per-selected-expert byte offset.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_pair_swiglu_iq1_s_addr(
        &self,
        gate_buf: &metal::Buffer,
        up_buf: &metal::Buffer,
        gate_off: &[u64],
        up_off: &[u64],
        x: &[f32],
        weights: &[f32],
        n_active: usize,
        d_in: usize,
        d_ffn: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self
            .ensure_glm_pair_swiglu_iq1_s_addr_pipeline()?
            .to_owned();
        let grid = self.ensure_glm_iq1s_grid_buf();
        let (gbase, ubase) = (gate_buf.gpu_address(), up_buf.gpu_address());
        let gaddr: Vec<u64> = gate_off.iter().map(|&o| gbase + o).collect();
        let uaddr: Vec<u64> = up_off.iter().map(|&o| ubase + o).collect();
        let ga_buf = new_input_buffer(&self.device, &gaddr);
        let ua_buf = new_input_buffer(&self.device, &uaddr);
        let x_buf = new_input_buffer(&self.device, x);
        let mid_buf = new_output_buffer::<f32>(&self.device, n_active * d_ffn);
        let w_buf = new_input_buffer(&self.device, weights);
        let (nsg, n_r0): (u64, u64) = (2, 4);
        let n_row_tg = (d_ffn as u64 + nsg * n_r0 - 1) / (nsg * n_r0);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &ga_buf, 0);
        crate::macos::cc_sb(enc, 1, &ua_buf, 0);
        crate::macos::cc_sb(enc, 2, &x_buf, 0);
        crate::macos::cc_sb(enc, 3, &mid_buf, 0);
        crate::macos::cc_sb(enc, 4, &w_buf, 0);
        crate::macos::cc_sb(enc, 5, &grid, 0);
        let (di, df, na) = (d_in as u32, d_ffn as u32, n_active as u32);
        enc.set_bytes(6, 4, &di as *const _ as *const _);
        enc.set_bytes(7, 4, &df as *const _ as *const _);
        enc.set_bytes(8, 4, &na as *const _ as *const _);
        enc.use_resource(gate_buf, metal::MTLResourceUsage::Read);
        enc.use_resource(up_buf, metal::MTLResourceUsage::Read);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_row_tg, 1, n_active as u64),
            metal::MTLSize::new(32, nsg, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_pair_swiglu_iq1_s_addr_buf");
        Ok(unsafe { read_buffer::<f32>(&mid_buf, n_active * d_ffn) })
    }

    /// ADDR IQ3_XXS down+sum8: reads each expert's down via its gpuAddress.
    pub(crate) fn ensure_glm_down_sum_iq3_xxs_addr_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_down_sum_iq3_xxs_addr_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define NSG 2\n\
#define N_R0 4\n\
kernel void ds4_kernel_glm_down_sum_iq3_xxs_addr(\n\
        device const ulong *down_addrs [[buffer(0)]],\n\
        device const float *mid        [[buffer(1)]],\n\
        device float       *out        [[buffer(2)]],\n\
        device const uint  *grid       [[buffer(3)]],\n\
        device const uchar *ksigns     [[buffer(4)]],\n\
        constant uint      &d_ffn      [[buffer(5)]],\n\
        constant uint      &hidden     [[buffer(6)]],\n\
        constant uint      &n_active   [[buffer(7)]],\n\
        uint3  tgpig[[threadgroup_position_in_grid]],\n\
        ushort tiisg[[thread_index_in_simdgroup]],\n\
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {\n\
    const int first_row = ((int)tgpig.x * NSG + (int)sgitg) * N_R0;\n\
    const uint nb = d_ffn / 256u;\n\
    const uint nb32 = nb * 8u;\n\
    const uint nb01 = nb * 98u;\n\
    float sumf[N_R0] = {0.f};\n\
    const uint ix = tiisg;\n\
    for (uint es = 0u; es < n_active; es++) {\n\
        device const uchar *xe = (device const uchar*)(down_addrs[es]) + (ulong)first_row*nb01;\n\
        device const float *y4 = mid + (ulong)es*d_ffn + 32u*ix;\n\
        for (uint ib32 = ix; ib32 < nb32; ib32 += 32u) {\n\
            float yl[32];\n\
            for (short i=0;i<32;i++) yl[i]=y4[i];\n\
            const uint ibl = ib32/8u;\n\
            const uint ib  = ib32%8u;\n\
            for (short row=0; row<N_R0; row++) {\n\
                device const uchar *blk = xe + (ulong)row*nb01 + (ulong)ibl*98ul;\n\
                const float dsc = (float)as_type<half>(ushort((ushort)blk[0] | ((ushort)blk[1]<<8)));\n\
                device const uchar *qs = blk + 2 + 8u*ib;\n\
                device const uchar *sas = blk + 66 + 4u*ib;\n\
                const uint aux32 = (uint)sas[0] | ((uint)sas[1]<<8) | ((uint)sas[2]<<16) | ((uint)sas[3]<<24);\n\
                const float db = dsc * (0.5f + (float)(aux32>>28)) * 0.5f;\n\
                float s = 0.f;\n\
                for (short l=0;l<4;l++) {\n\
                    const uchar signs = ksigns[(aux32 >> (7u*l)) & 127u];\n\
                    const uint g1 = grid[qs[2*l]];\n\
                    const uint g2 = grid[qs[2*l+1]];\n\
                    for (short j=0;j<4;j++) {\n\
                        const int gv = (int)(char)((g1 >> (8u*j)) & 0xffu);\n\
                        const float sg = ((signs >> j) & 1u) ? -1.f : 1.f;\n\
                        s += db * (float)gv * sg * yl[8*l+j];\n\
                    }\n\
                    for (short j=0;j<4;j++) {\n\
                        const int gv = (int)(char)((g2 >> (8u*j)) & 0xffu);\n\
                        const float sg = ((signs >> (j+4u)) & 1u) ? -1.f : 1.f;\n\
                        s += db * (float)gv * sg * yl[8*l+4+j];\n\
                    }\n\
                }\n\
                sumf[row] += s;\n\
            }\n\
            y4 += 32u*32u;\n\
        }\n\
    }\n\
    for (int row=0; row<N_R0 && first_row+row < (int)hidden; row++) {\n\
        const float r = simd_sum(sumf[row]);\n\
        if (tiisg == 0) out[first_row+row] = r;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("iq3_addr compile: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_down_sum_iq3_xxs_addr", None)
            .map_err(|e| anyhow::anyhow!("iq3_addr lookup: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("iq3_addr pso: {}", e))?;
        let _ = self.glm_down_sum_iq3_xxs_addr_pipeline.set(pso);
        Ok(self.glm_down_sum_iq3_xxs_addr_pipeline.get().unwrap())
    }

    /// ADDR IQ3_XXS down+sum8 — whole-tensor no-copy buffer + expert offsets + lazy
    /// use_resource (antirez design).
    pub(crate) fn glm_down_sum_iq3_xxs_addr(
        &self,
        down_buf: &metal::Buffer,
        down_off: &[u64],
        mid: &[f32],
        n_active: usize,
        d_ffn: usize,
        hidden: usize,
    ) -> Result<Vec<f32>> {
        let pipeline = self.ensure_glm_down_sum_iq3_xxs_addr_pipeline()?.to_owned();
        let grid = self.ensure_glm_iq3xxs_grid_buf();
        let ksigns = self.ensure_glm_iq_ksigns_buf();
        let dbase = down_buf.gpu_address();
        let daddr: Vec<u64> = down_off.iter().map(|&o| dbase + o).collect();
        let da_buf = new_input_buffer(&self.device, &daddr);
        let mid_buf = new_input_buffer(&self.device, mid);
        let out_buf = new_output_buffer::<f32>(&self.device, hidden);
        let (nsg, n_r0): (u64, u64) = (2, 4);
        let n_row_tg = (hidden as u64 + nsg * n_r0 - 1) / (nsg * n_r0);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &da_buf, 0);
        crate::macos::cc_sb(enc, 1, &mid_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        crate::macos::cc_sb(enc, 3, &grid, 0);
        crate::macos::cc_sb(enc, 4, &ksigns, 0);
        let (df, hd, na) = (d_ffn as u32, hidden as u32, n_active as u32);
        enc.set_bytes(5, 4, &df as *const _ as *const _);
        enc.set_bytes(6, 4, &hd as *const _ as *const _);
        enc.set_bytes(7, 4, &na as *const _ as *const _);
        enc.use_resource(down_buf, metal::MTLResourceUsage::Read);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_row_tg, 1, 1),
            metal::MTLSize::new(32, nsg, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_down_sum_iq3_xxs_addr");
        Ok(unsafe { read_buffer::<f32>(&out_buf, hidden) })
    }

    /// LayerNorm over one row: `out[d] = (x[d]-mean)/sqrt(var+eps)·w[d] +
    /// b[d]`, mean/var over `dim`. Matches `glm5_ref::layer_norm` (rows==1).
    pub(crate) fn ensure_glm_layer_norm_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_layer_norm_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_layer_norm(\n\
        device const float *x   [[buffer(0)]],\n\
        device const float *w   [[buffer(1)]],\n\
        device const float *b   [[buffer(2)]],\n\
        device float       *out [[buffer(3)]],\n\
        constant uint      &dim [[buffer(4)]],\n\
        constant float     &eps [[buffer(5)]],\n\
        uint lid  [[thread_position_in_threadgroup]],\n\
        uint tcnt [[threads_per_threadgroup]]) {\n\
    threadgroup float scratch[256];\n\
    float s = 0.0f;\n\
    for (uint d = lid; d < dim; d += tcnt) s += x[d];\n\
    scratch[lid] = s;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint k = tcnt / 2u; k > 0u; k >>= 1u) {\n\
        if (lid < k) scratch[lid] += scratch[lid + k];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    threadgroup float mean;\n\
    if (lid == 0u) mean = scratch[0] / (float)dim;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    float v = 0.0f;\n\
    for (uint d = lid; d < dim; d += tcnt) { float c = x[d] - mean; v += c * c; }\n\
    scratch[lid] = v;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint k = tcnt / 2u; k > 0u; k >>= 1u) {\n\
        if (lid < k) scratch[lid] += scratch[lid + k];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    threadgroup float inv;\n\
    if (lid == 0u) inv = 1.0f / sqrt(scratch[0] / (float)dim + eps);\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint d = lid; d < dim; d += tcnt) out[d] = (x[d] - mean) * inv * w[d] + b[d];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_layer_norm compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_layer_norm", None)
            .map_err(|e| anyhow::anyhow!("glm_layer_norm lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_layer_norm pipeline build failed: {}", e))?;
        let _ = self.glm_layer_norm_pipeline.set(pso);
        Ok(self.glm_layer_norm_pipeline.get().unwrap())
    }

    /// q-split: one thread per head splits `q[hh·qhd ..]` into the nope part
    /// (copied) and the pe part (interleaved-RoPE'd at `pos`), scattering into the
    /// square LAST row (`last = n_kv-1`) of `q_nope_sq[n_kv·nh·qk_nope]` /
    /// `q_pe_sq[n_kv·nh·qk_rope]` (the rest stays zero). Matches the host split +
    /// `glm_rope_interleaved` exactly.
    pub(crate) fn ensure_glm_q_split_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_q_split_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_q_split(\n\
        device const float *q          [[buffer(0)]],\n\
        device float       *q_nope_sq  [[buffer(1)]],\n\
        device float       *q_pe_sq    [[buffer(2)]],\n\
        constant uint  &nh      [[buffer(3)]],\n\
        constant uint  &qhd     [[buffer(4)]],\n\
        constant uint  &qk_nope [[buffer(5)]],\n\
        constant uint  &qk_rope [[buffer(6)]],\n\
        constant uint  &n_kv    [[buffer(7)]],\n\
        constant uint  &pos     [[buffer(8)]],\n\
        constant float &theta   [[buffer(9)]],\n\
        uint hh [[thread_position_in_grid]]) {\n\
    if (hh >= nh) return;\n\
    uint last = n_kv - 1u;\n\
    device const float *qh = q + (ulong)hh * qhd;\n\
    uint nope_base = (last * nh + hh) * qk_nope;\n\
    for (uint d = 0u; d < qk_nope; d++) q_nope_sq[nope_base + d] = qh[d];\n\
    uint pe_base = (last * nh + hh) * qk_rope;\n\
    uint half_dim = qk_rope / 2u;\n\
    float fpos = (float)pos;\n\
    for (uint pair = 0u; pair < half_dim; pair++) {\n\
        float exponent = -2.0f * (float)pair / (float)qk_rope;\n\
        float freq = pow(theta, exponent);\n\
        float ang = fpos * freq;\n\
        float s = sin(ang);\n\
        float c = cos(ang);\n\
        float a = qh[qk_nope + 2u * pair];\n\
        float b = qh[qk_nope + 2u * pair + 1u];\n\
        q_pe_sq[pe_base + 2u * pair]      = a * c - b * s;\n\
        q_pe_sq[pe_base + 2u * pair + 1u] = a * s + b * c;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_q_split compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_q_split", None)
            .map_err(|e| anyhow::anyhow!("glm_q_split lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_q_split pipeline build failed: {}", e))?;
        let _ = self.glm_q_split_pipeline.set(pso);
        Ok(self.glm_q_split_pipeline.get().unwrap())
    }

    /// In-kernel absorb. `w` = k_b or v_b (f32), `latent` = `[n_kv×kv_lora]`,
    /// strides `(s_dd,s_l,s_hh)` per the tensor layout. Returns `[nh×n_kv×out_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_absorb_impl(
        &self,
        w: &[f32],
        latent: &[f32],
        kv_lora: usize,
        out_dim: usize,
        n_kv: usize,
        nh: usize,
        s_dd: usize,
        s_l: usize,
        s_hh: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            latent.len() == n_kv * kv_lora,
            "glm_absorb: latent {} != {n_kv}*{kv_lora}",
            latent.len()
        );
        anyhow::ensure!(
            kv_lora > 0 && out_dim > 0 && n_kv > 0 && nh > 0,
            "glm_absorb: empty dims"
        );
        let total = nh * n_kv * out_dim;
        let pipeline = self.ensure_glm_absorb_pipeline()?.to_owned();
        let w_buf = new_input_buffer(&self.device, w);
        let lat_buf = new_input_buffer(&self.device, latent);
        let out_buf = new_output_buffer::<f32>(&self.device, total);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < kv_lora as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &lat_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let vals: [u32; 7] = [
            kv_lora as u32,
            out_dim as u32,
            n_kv as u32,
            nh as u32,
            s_dd as u32,
            s_l as u32,
            s_hh as u32,
        ];
        for (i, v) in vals.iter().enumerate() {
            enc.set_bytes((3 + i) as u64, 4, v as *const _ as *const _);
        }
        // Buffers 10/11/12 (lat_base, out_stride, out_base) are NOT optional: the kernel
        // reads all three and writes out[((hh*out_stride + out_base + t)*out_dim + o].
        // Commit 1fd3dc285 added them to the kernel and to deferred.rs but missed these two
        // standalone impls, leaving them unbound — reading an unbound `constant` is UB, and
        // if it read 0 then out_stride=0 collapses every head onto one region. Contiguous
        // output here: lat_base=0, out_stride=n_kv, out_base=0 (matches deferred.rs:3944).
        let (lb, os, ob) = (0u32, n_kv as u32, 0u32);
        enc.set_bytes(10, 4, &lb as *const _ as *const _);
        enc.set_bytes(11, 4, &os as *const _ as *const _);
        enc.set_bytes(12, 4, &ob as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(total as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_absorb_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, total) })
    }

    /// Get (or build+cache) the uploaded f32 buffer for a CONSTANT weight, keyed
    /// by `name`. On a hit, `dequant` is NOT called — both the dequant and the
    /// per-token upload are skipped. The weights are constant across tokens.
    pub(crate) fn cached_f32_buf(
        &self,
        name: &str,
        dequant: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<metal::Buffer> {
        if let Ok(cache) = self.glm_f32_weight_cache.lock() {
            if let Some(b) = cache.get(name) {
                return Ok(b.clone());
            }
        }
        let w = dequant()?;
        let buf = new_input_buffer(&self.device, &w);
        if let Ok(mut cache) = self.glm_f32_weight_cache.lock() {
            cache.insert(name.to_string(), buf.clone());
        }
        // DS4_GLM_PIN_DENSE — declare this dense/attention/router/k_b/v_b weight resident in
        // the queue's MTLResidencySet, ONCE, the first time it is dequantized.
        //
        // MEASURED root cause (2026-07-16, see glm52-antirez-ab-baseline): a GLM decode
        // step is 78-93% PRE (commit->GPU-start idle), and it does NOT come from page-in —
        // a fully-resident model still shows PRE at 93% of every barrier cb. It is the
        // Metal driver doing VM validation / residency accounting for the weight
        // allocations a cb references, on EVERY commit, because the GLM path builds no
        // residency set (`request_model_residency` early-returns on empty `expert_weights`,
        // which is exactly the GLM case). antirez pins his model views in ONE residency set
        // at load — his own comment: "VM validation and residency accounting would look
        // like model compute" — so his commits skip it (5.4 ms/layer vs our 61 ms).
        //
        // This pins ONLY the bounded f32 weight cache (~0.5 GB, 75 tensors: dense + lm_head
        // + k_b/v_b, the buffers the attention+router BARRIER cbs reference). It does NOT
        // touch the 211 GB streaming experts — pinning those is what wedged DS4_PIN_WEIGHTS
        // / DS4_MOE_SHARDBUF (over-budget residency thrash). Residency is a hint, not a
        // compute change, so decode stays byte-identical; gated off until measured.
        if ds4_engine::env_flags::flag_enabled("DS4_GLM_PIN_DENSE", false) {
            self.glm_slab_pin_resident(&[&buf]);
        }
        Ok(buf)
    }

    /// Total resident bytes held by the name-keyed f32 weight cache (dense
    /// projections + lm_head + k_b/v_b as f32). The primary GPU-memory footprint.
    pub(crate) fn glm_f32_cache_bytes(&self) -> (usize, usize) {
        self.glm_f32_weight_cache
            .lock()
            .map(|c| (c.len(), c.values().map(|b| b.length() as usize).sum()))
            .unwrap_or((0, 0))
    }

    /// Get (or build+cache) the uploaded f32 buffer for a hot MoE expert, keyed by
    /// `key` (`name#e`), through the bounded LRU. On a hit, `dequant` is NOT called
    /// — both the dequant and the per-token upload are skipped. Unlike
    /// `cached_f32_buf`, this is bounded (DS4_GLM_EXPERT_CACHE_MB) so the 256-expert
    /// pool can't blow the streaming working set: cold experts re-dequant.
    pub(crate) fn cached_expert_f32_buf(
        &self,
        key: &str,
        dequant: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<metal::Buffer> {
        if let Ok(mut lru) = self.glm_expert_lru.lock() {
            if let Some(b) = lru.get(key) {
                return Ok(b);
            }
        }
        let w = dequant()?;
        let bytes = std::mem::size_of_val(w.as_slice());
        let buf = new_input_buffer(&self.device, &w);
        if let Ok(mut lru) = self.glm_expert_lru.lock() {
            lru.insert(key, buf.clone(), bytes);
        }
        Ok(buf)
    }

    /// `glm_absorb` reading the weight from the name-keyed f32 cache (k_b/v_b are
    /// constant → dequant + upload once, reuse every token).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_absorb_cached_impl(
        &self,
        name: &str,
        dequant: impl FnOnce() -> Result<Vec<f32>>,
        latent: &[f32],
        kv_lora: usize,
        out_dim: usize,
        n_kv: usize,
        nh: usize,
        s_dd: usize,
        s_l: usize,
        s_hh: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            latent.len() == n_kv * kv_lora,
            "glm_absorb: latent {} != {n_kv}*{kv_lora}",
            latent.len()
        );
        anyhow::ensure!(
            kv_lora > 0 && out_dim > 0 && n_kv > 0 && nh > 0,
            "glm_absorb: empty dims"
        );
        let total = nh * n_kv * out_dim;
        let pipeline = self.ensure_glm_absorb_pipeline()?.to_owned();
        let w_buf = self.cached_f32_buf(name, dequant)?;
        let lat_buf = new_input_buffer(&self.device, latent);
        let out_buf = new_output_buffer::<f32>(&self.device, total);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < kv_lora as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &w_buf, 0);
        crate::macos::cc_sb(enc, 1, &lat_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let vals: [u32; 7] = [
            kv_lora as u32,
            out_dim as u32,
            n_kv as u32,
            nh as u32,
            s_dd as u32,
            s_l as u32,
            s_hh as u32,
        ];
        for (i, v) in vals.iter().enumerate() {
            enc.set_bytes((3 + i) as u64, 4, v as *const _ as *const _);
        }
        // Buffers 10/11/12 (lat_base, out_stride, out_base) are NOT optional: the kernel
        // reads all three and writes out[((hh*out_stride + out_base + t)*out_dim + o].
        // Commit 1fd3dc285 added them to the kernel and to deferred.rs but missed these two
        // standalone impls, leaving them unbound — reading an unbound `constant` is UB, and
        // if it read 0 then out_stride=0 collapses every head onto one region. Contiguous
        // output here: lat_base=0, out_stride=n_kv, out_base=0 (matches deferred.rs:3944).
        let (lb, os, ob) = (0u32, n_kv as u32, 0u32);
        enc.set_bytes(10, 4, &lb as *const _ as *const _);
        enc.set_bytes(11, 4, &os as *const _ as *const _);
        enc.set_bytes(12, 4, &ob as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(total as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_absorb_cached_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, total) })
    }

    // ───────────────────────── rms_norm (f32) ───────────────────────────

    /// Build (or fetch cached) a plain f32 RMSNorm pipeline:
    /// `out[d] = x[d] / sqrt(mean(x^2)+eps) * gamma[d]`. One threadgroup
    /// covers the single row; simd-reduced sum of squares.
    pub(crate) fn ensure_glm_rms_norm_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_rms_norm_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_rms_norm(\n\
        device const float *x     [[buffer(0)]],\n\
        device const float *gamma [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &dim   [[buffer(3)]],\n\
        constant float     &eps   [[buffer(4)]],\n\
        uint lid  [[thread_position_in_threadgroup]],\n\
        uint tcnt [[threads_per_threadgroup]]) {\n\
    float ss = 0.0f;\n\
    for (uint d = lid; d < dim; d += tcnt) ss += x[d] * x[d];\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = ss;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    threadgroup float inv;\n\
    if (lid == 0u) inv = 1.0f / sqrt(scratch[0] / (float)dim + eps);\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint d = lid; d < dim; d += tcnt) out[d] = x[d] * inv * gamma[d];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_rms_norm library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_rms_norm", None)
            .map_err(|e| anyhow::anyhow!("glm_rms_norm function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_rms_norm pipeline build failed: {}", e))?;
        let _ = self.glm_rms_norm_pipeline.set(pso);
        Ok(self.glm_rms_norm_pipeline.get().unwrap())
    }

    /// Batched RMS-norm: one threadgroup per row, `rows` rows of `dim` in ONE
    /// dispatch. Per-row reduction identical to `ds4_kernel_glm_rms_norm` → bit-
    /// identical to looping the single-row kernel.
    pub(crate) fn ensure_glm_rms_norm_rows_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_rms_norm_rows_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_rms_norm_rows(\n\
        device const float *x     [[buffer(0)]],\n\
        device const float *gamma [[buffer(1)]],\n\
        device float       *out   [[buffer(2)]],\n\
        constant uint      &dim   [[buffer(3)]],\n\
        constant float     &eps   [[buffer(4)]],\n\
        constant uint      &rows  [[buffer(5)]],\n\
        uint row  [[threadgroup_position_in_grid]],\n\
        uint lid  [[thread_position_in_threadgroup]],\n\
        uint tcnt [[threads_per_threadgroup]]) {\n\
    if (row >= rows) return;\n\
    device const float *xr = x + (ulong)row * dim;\n\
    device float *outr = out + (ulong)row * dim;\n\
    float ss = 0.0f;\n\
    for (uint d = lid; d < dim; d += tcnt) ss += xr[d] * xr[d];\n\
    threadgroup float scratch[256];\n\
    scratch[lid] = ss;\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
        if (lid < s) scratch[lid] += scratch[lid + s];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    threadgroup float inv;\n\
    if (lid == 0u) inv = 1.0f / sqrt(scratch[0] / (float)dim + eps);\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    for (uint d = lid; d < dim; d += tcnt) outr[d] = xr[d] * inv * gamma[d];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_rms_norm_rows compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_rms_norm_rows", None)
            .map_err(|e| anyhow::anyhow!("glm_rms_norm_rows lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_rms_norm_rows pipeline build failed: {}", e))?;
        let _ = self.glm_rms_norm_rows_pipeline.set(pso);
        Ok(self.glm_rms_norm_rows_pipeline.get().unwrap())
    }

    /// Batched RMS-norm over `rows` rows of `dim` (`out[r,d]`), one dispatch.
    /// Bit-identical to `glm_rms_norm_impl` per row.
    pub(crate) fn glm_rms_norm_rows_impl(
        &self,
        x: &[f32],
        gamma: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            gamma.len() == dim,
            "glm_rms_norm_rows: gamma {} != dim {dim}",
            gamma.len()
        );
        anyhow::ensure!(
            rows > 0 && dim > 0 && x.len() == rows * dim,
            "glm_rms_norm_rows: dims"
        );
        let pipeline = self.ensure_glm_rms_norm_rows_pipeline()?.to_owned();
        let x_buf = new_input_buffer(&self.device, x);
        let g_buf = new_input_buffer(&self.device, gamma);
        let out_buf = new_output_buffer::<f32>(&self.device, rows * dim);
        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < dim as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &x_buf, 0);
        crate::macos::cc_sb(enc, 1, &g_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let (dd, rw) = (dim as u32, rows as u32);
        enc.set_bytes(3, 4, &dd as *const _ as *const _);
        enc.set_bytes(4, 4, &eps as *const _ as *const _);
        enc.set_bytes(5, 4, &rw as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(rows as u64, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_rms_norm_rows_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, rows * dim) })
    }

    /// Build (or fetch cached) the Qwen2 single-query decode-attention pipeline.
    ///
    /// One threadgroup per query head (`nh` groups), `dh` threads — thread `e`
    /// owns output dim `e`. Streams the KV cache with an online (flash) softmax:
    /// per key `t`, the `dh` threads cooperatively reduce the `qh·k[t]` dot, then
    /// each thread folds `p·v[t][e]` into its running accumulator with the standard
    /// max-rescale. GQA: `kvh = head / group`. Output equals the per-head CPU
    /// softmax to fp tolerance (parallel dot-reduction reorders the sum, so NOT
    /// bit-exact with the sequential CPU loop). Requires `dh` a power of two ≤ 256.
    pub(crate) fn ensure_qwen_attn_decode_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_decode_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_attn_decode(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &seq    [[buffer(7)]],\n\
        constant float     &scale  [[buffer(8)]],\n\
        uint hg   [[threadgroup_position_in_grid]],\n\
        uint e    [[thread_position_in_threadgroup]],\n\
        uint tcnt [[threads_per_threadgroup]]) {\n\
    uint kvh = hg / group;\n\
    float qe = q[hg * dh + e];\n\
    threadgroup float red[256];\n\
    threadgroup float s_sh;\n\
    float acc = 0.0f;\n\
    float m = -INFINITY;\n\
    float l = 0.0f;\n\
    for (uint t = 0u; t < seq; t++) {\n\
        ulong base = (ulong)t * kv_row + (ulong)kvh * dh;\n\
        red[e] = qe * kc[base + e];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
            if (e < s) red[e] += red[e + s];\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
        if (e == 0u) s_sh = red[0] * scale;\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        float s = s_sh;\n\
        float m_new = max(m, s);\n\
        float corr = exp(m - m_new);\n\
        float p = exp(s - m_new);\n\
        l = l * corr + p;\n\
        acc = acc * corr + p * vc[base + e];\n\
        m = m_new;\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    out[hg * dh + e] = (l > 0.0f) ? (acc / l) : 0.0f;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_decode", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode pipeline build failed: {}", e))?;
        let _ = self.qwen_attn_decode_pipeline.set(pso);
        Ok(self.qwen_attn_decode_pipeline.get().unwrap())
    }

    /// Qwen-parity Phase 3: flash-attention-vec single-query decode. Same inputs/outputs as
    /// `ds4_kernel_qwen_attn_decode`, but 32 lanes/head (one simdgroup), each owning the
    /// strided elements {e, e+32, …} of the head (dh/32 each, dh must be a multiple of 32),
    /// with the Q·K dot reduced by `simd_sum` — so there are ZERO threadgroup barriers, vs the
    /// tree kernel's ~7 barriers per KV position × seq. Same streaming-softmax recurrence
    /// (identical math; accumulation order differs ⇒ argmax-identical, certify via
    /// DS4_QWEN_FAST=verify). GQA via `group = nh/nkv` (KV broadcast, no duplication).
    ///
    /// ⚠ MEASURED REGRESSION — default-OFF, do not enable. On-box best-of-3 it is SLOWER at
    /// every context (1.5B short −14%, seq~2048 −41%; 4B −8%). Removing the barriers did not
    /// help: this design uses 32 threads/head (vs the tree kernel's 128) and strided KV reads,
    /// so it loses 4× occupancy + memory coalescing, and BOTH kernels still loop KV serially
    /// (no KV-block parallelism). A real flash_attn_ext_vec must parallelize ACROSS KV blocks
    /// (NSG simdgroups × NCPSG positions each, register partials, cross-simdgroup flash-combine)
    /// — a larger rewrite. Kept behind `DS4_QWEN_FLASH_ATTN=1` as a coherent reference + the
    /// negative-result marker for that future work.
    /// SPLIT-K DECODE ATTENTION (flash-decoding), pass 1 of 2.
    ///
    /// Decode attention was dispatched as `MTLSize(nh,1,1)` -- 32 threadgroups for the WHOLE
    /// attention, one per head, each serially walking every key. That is ~32 outstanding memory
    /// operations across the entire GPU, and it read the KV ring at ~3.6 GB/s, about 1% of this
    /// box's ~400 GB/s. Decode therefore fell from 22.7 tok/s at ctx=128 to 1.4 at ctx=8192.
    ///
    /// This partitions the KEY RANGE across `nsplit` threadgroups per head, so the grid becomes
    /// (nh, nsplit) and the KV read is parallel. Each threadgroup runs the same online softmax
    /// over its own slice and emits a partial (m, l, acc); `..._combine` merges them.
    ///
    /// ⚠ NOT bit-identical to the serial kernel: the same values are summed in a different
    /// order. Mathematically equivalent -- the merge is the standard online-softmax combine.
    pub(crate) fn ensure_qwen_attn_decode_splitk_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_decode_splitk_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_attn_decode_splitk(\n\
        device const float *q       [[buffer(0)]],\n\
        device const float *kc      [[buffer(1)]],\n\
        device const float *vc      [[buffer(2)]],\n\
        device float       *pacc    [[buffer(3)]],\n\
        device float       *pm      [[buffer(4)]],\n\
        device float       *pl      [[buffer(5)]],\n\
        constant uint      &dh      [[buffer(6)]],\n\
        constant uint      &kv_row  [[buffer(7)]],\n\
        constant uint      &group   [[buffer(8)]],\n\
        constant uint      &seq     [[buffer(9)]],\n\
        constant float     &scale   [[buffer(10)]],\n\
        constant uint      &nsplit  [[buffer(11)]],\n\
        /* Metal requires these position attributes to be consistently scalar or same-width\n\
           vectors; mixing uint2 with uint is a compile error. */\n\
        uint3  gid  [[threadgroup_position_in_grid]],\n\
        uint3  tpos [[thread_position_in_threadgroup]],\n\
        uint3  tsz  [[threads_per_threadgroup]]) {\n\
    const uint e    = tpos.x;\n\
    const uint tcnt = tsz.x;\n\
    const uint hg  = gid.x;\n\
    const uint sp  = gid.y;\n\
    const uint kvh = hg / group;\n\
    /* ceil-divide so the last split takes the remainder; an empty split exits with\n\
       m=-INF and l=0, which the combine pass skips. */\n\
    const uint chunk = (seq + nsplit - 1u) / nsplit;\n\
    const uint tbeg  = sp * chunk;\n\
    const uint tend  = min(tbeg + chunk, seq);\n\
    const uint po    = (hg * nsplit + sp);\n\
    if (tbeg >= tend) {\n\
        pacc[po * dh + e] = 0.0f;\n\
        if (e == 0u) { pm[po] = -INFINITY; pl[po] = 0.0f; }\n\
        return;\n\
    }\n\
    const float qe = q[hg * dh + e];\n\
    threadgroup float red[256];\n\
    threadgroup float s_sh;\n\
    float acc = 0.0f;\n\
    float m = -INFINITY;\n\
    float l = 0.0f;\n\
    for (uint t = tbeg; t < tend; t++) {\n\
        const ulong base = (ulong)t * kv_row + (ulong)kvh * dh;\n\
        red[e] = qe * kc[base + e];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint sr = tcnt / 2u; sr > 0u; sr >>= 1u) {\n\
            if (e < sr) red[e] += red[e + sr];\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
        if (e == 0u) s_sh = red[0] * scale;\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        const float sv = s_sh;\n\
        const float m_new = max(m, sv);\n\
        const float corr = exp(m - m_new);\n\
        const float pv = exp(sv - m_new);\n\
        l = l * corr + pv;\n\
        acc = acc * corr + pv * vc[base + e];\n\
        m = m_new;\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    pacc[po * dh + e] = acc;\n\
    if (e == 0u) { pm[po] = m; pl[po] = l; }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode_splitk compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_qwen_attn_decode_splitk", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode_splitk lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode_splitk pipeline failed: {}", e))?;
        let _ = self.qwen_attn_decode_splitk_pipeline.set(pso);
        Ok(self.qwen_attn_decode_splitk_pipeline.get().unwrap())
    }

    /// SPLIT-K DECODE ATTENTION, pass 2: merge the per-split partials.
    ///
    /// Standard online-softmax combine: take the global max over splits, reweight each split's
    /// (l, acc) by exp(m_i - m_global), sum, divide. Splits that saw no keys carry m=-INF and
    /// are skipped -- reweighting them would produce exp(-INF - m) = 0 anyway, but the explicit
    /// skip avoids -INF minus -INF = NaN when EVERY split is empty.
    pub(crate) fn ensure_qwen_attn_decode_combine_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_decode_combine_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_attn_decode_combine(\n\
        device const float *pacc   [[buffer(0)]],\n\
        device const float *pm     [[buffer(1)]],\n\
        device const float *pl     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &nsplit [[buffer(5)]],\n\
        uint hg [[threadgroup_position_in_grid]],\n\
        uint e  [[thread_position_in_threadgroup]]) {\n\
    float m = -INFINITY;\n\
    for (uint s = 0u; s < nsplit; s++) m = max(m, pm[hg * nsplit + s]);\n\
    if (m == -INFINITY) { out[hg * dh + e] = 0.0f; return; }\n\
    float l = 0.0f;\n\
    float acc = 0.0f;\n\
    for (uint s = 0u; s < nsplit; s++) {\n\
        const uint po = hg * nsplit + s;\n\
        const float mi = pm[po];\n\
        if (mi == -INFINITY) continue;\n\
        const float w = exp(mi - m);\n\
        l   += pl[po] * w;\n\
        acc += pacc[po * dh + e] * w;\n\
    }\n\
    out[hg * dh + e] = (l > 0.0f) ? (acc / l) : 0.0f;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode_combine compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_qwen_attn_decode_combine", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode_combine lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("qwen_attn_decode_combine pipeline failed: {}", e))?;
        let _ = self.qwen_attn_decode_combine_pipeline.set(pso);
        Ok(self.qwen_attn_decode_combine_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_qwen_attn_flash_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_flash_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_attn_flash(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &seq    [[buffer(7)]],\n\
        constant float     &scale  [[buffer(8)]],\n\
        uint hg   [[threadgroup_position_in_grid]],\n\
        uint e    [[thread_position_in_threadgroup]]) {\n\
    const uint kvh = hg / group;\n\
    float qreg[8];\n\
    float acc[8];\n\
    uint nj = 0u;\n\
    for (uint j = 0u; e + j*32u < dh; j++) { qreg[j] = q[hg*dh + e + j*32u]; acc[j] = 0.0f; nj++; }\n\
    float m = -INFINITY;\n\
    float l = 0.0f;\n\
    for (uint t = 0u; t < seq; t++) {\n\
        const ulong base = (ulong)t * kv_row + (ulong)kvh * dh;\n\
        float partial = 0.0f;\n\
        for (uint j = 0u; j < nj; j++) partial += qreg[j] * kc[base + e + j*32u];\n\
        const float s = simd_sum(partial) * scale;\n\
        const float m_new = max(m, s);\n\
        const float corr = exp(m - m_new);\n\
        const float p = exp(s - m_new);\n\
        l = l * corr + p;\n\
        for (uint j = 0u; j < nj; j++) acc[j] = acc[j] * corr + p * vc[base + e + j*32u];\n\
        m = m_new;\n\
    }\n\
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
    for (uint j = 0u; j < nj; j++) out[hg*dh + e + j*32u] = acc[j] * inv;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_flash compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_flash", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_flash lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_flash pipeline build failed: {}", e))?;
        let _ = self.qwen_attn_flash_pipeline.set(pso);
        Ok(self.qwen_attn_flash_pipeline.get().unwrap())
    }

    /// Qwen2 single-query decode attention on the GPU. `q` is `[nh*dh]` (rotated),
    /// `kc`/`vc` are the layer KV cache `[seq * kv_row]` (`kv_row = nkv*dh`, layout
    /// `[pos][kv_head][dh]`). Returns `attn_out` `[nh*dh]`. GQA via `group = nh/nkv`.
    /// fp-equivalent to the per-head CPU softmax (see pipeline doc).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qwen_attn_decode_impl(
        &self,
        q: &[f32],
        kc: &[f32],
        vc: &[f32],
        nh: usize,
        dh: usize,
        kv_row: usize,
        group: usize,
        seq: usize,
        scale: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            dh.is_power_of_two() && dh <= 256,
            "qwen_attn_decode: dh {dh} must be pow2 ≤ 256"
        );
        anyhow::ensure!(
            q.len() == nh * dh,
            "qwen_attn_decode: q {} != nh*dh {}",
            q.len(),
            nh * dh
        );
        anyhow::ensure!(
            seq > 0 && group >= 1,
            "qwen_attn_decode: seq {seq} group {group}"
        );
        anyhow::ensure!(
            kc.len() >= seq * kv_row && vc.len() >= seq * kv_row,
            "qwen_attn_decode: kv cache too small"
        );
        let pipeline = self.ensure_qwen_attn_decode_pipeline()?.to_owned();
        let q_buf = new_input_buffer(&self.device, q);
        let k_buf = new_input_buffer(&self.device, &kc[..seq * kv_row]);
        let v_buf = new_input_buffer(&self.device, &vc[..seq * kv_row]);
        let out_buf = new_output_buffer::<f32>(&self.device, nh * dh);
        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &q_buf, 0);
        crate::macos::cc_sb(enc, 1, &k_buf, 0);
        crate::macos::cc_sb(enc, 2, &v_buf, 0);
        crate::macos::cc_sb(enc, 3, &out_buf, 0);
        let (dhu, kru, grpu, sequ) = (dh as u32, kv_row as u32, group as u32, seq as u32);
        enc.set_bytes(4, 4, &dhu as *const _ as *const _);
        enc.set_bytes(5, 4, &kru as *const _ as *const _);
        enc.set_bytes(6, 4, &grpu as *const _ as *const _);
        enc.set_bytes(7, 4, &sequ as *const _ as *const _);
        enc.set_bytes(8, 4, &scale as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(nh as u64, 1, 1),
            metal::MTLSize::new(dh as u64, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "qwen_attn_decode_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, nh * dh) })
    }

    // ───────── Qwen2 single-cb decode kernels (Phase 2 gguf-port) ─────────
    // Encode-into-BatchScope twins of the CPU RoPE / bias / KV-append glue in
    // `qwen_session`. Attention reuses `ds4_kernel_qwen_attn_decode` (same GQA
    // flash math, just bound to the resident KV ring).

    /// NEOX split-half RoPE over `n_heads * dh` floats: `out[head,i] / [head,i+half]`
    /// rotated by `freq = base^(-2i/dh)` at `pos`. Matches `glm5_ref::rope_apply`
    /// (Neox) to fp tolerance (Metal `pow`/`sincos` in f32 vs the CPU f64 freq).
    pub(crate) fn ensure_qwen_rope_neox_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_rope_neox_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_rope_neox(\n\
        device const float *x       [[buffer(0)]],\n\
        device float       *out     [[buffer(1)]],\n\
        constant uint      &dh       [[buffer(2)]],\n\
        constant uint      &base_pos [[buffer(3)]],\n\
        constant float     &theta    [[buffer(4)]],\n\
        constant uint      &n_heads  [[buffer(5)]],\n\
        constant uint      &n_tok    [[buffer(6)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    uint hd = dh / 2u;\n\
    uint per_tok = n_heads * hd;\n\
    if (gid >= n_tok * per_tok) return;\n\
    uint token = gid / per_tok;\n\
    uint rem = gid % per_tok;\n\
    uint head = rem / hd;\n\
    uint i = rem % hd;\n\
    float freq = pow(theta, -2.0f * (float)i / (float)dh);\n\
    float ang = (float)(base_pos + token) * freq;\n\
    float s = sin(ang), c = cos(ang);\n\
    uint bi = token * n_heads * dh + head * dh + i;\n\
    float a = x[bi];\n\
    float b = x[bi + hd];\n\
    out[bi] = a * c - b * s;\n\
    out[bi + hd] = a * s + b * c;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_rope_neox compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_rope_neox", None)
            .map_err(|e| anyhow::anyhow!("qwen_rope_neox lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_rope_neox pipeline failed: {}", e))?;
        let _ = self.qwen_rope_neox_pipeline.set(pso);
        Ok(self.qwen_rope_neox_pipeline.get().unwrap())
    }

    /// `out[i] = x[i] + bias[i]` over `n` floats (Qwen Q/K/V attention bias).
    pub(crate) fn ensure_qwen_bias_add_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_bias_add_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_bias_add(\n\
        device const float *x    [[buffer(0)]],\n\
        device const float *bias [[buffer(1)]],\n\
        device float       *out  [[buffer(2)]],\n\
        constant uint      &d    [[buffer(3)]],\n\
        constant uint      &rows [[buffer(4)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= d * rows) return;\n\
    out[gid] = x[gid] + bias[gid % d];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_bias_add compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_bias_add", None)
            .map_err(|e| anyhow::anyhow!("qwen_bias_add lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_bias_add pipeline failed: {}", e))?;
        let _ = self.qwen_bias_add_pipeline.set(pso);
        Ok(self.qwen_bias_add_pipeline.get().unwrap())
    }

    /// Store this token's K and V rows (`kv_row = nkv*dh` floats each) into the
    /// layer's resident KV ring buffers at position `slot`:
    /// `k_ring[slot*kv_row + j] = k[j]`, `v_ring[...] = v[j]`.
    pub(crate) fn ensure_qwen_kv_store_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_kv_store_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_kv_store(\n\
        device const float *k         [[buffer(0)]],\n\
        device const float *v         [[buffer(1)]],\n\
        device float       *k_ring    [[buffer(2)]],\n\
        device float       *v_ring    [[buffer(3)]],\n\
        constant uint      &kv_row    [[buffer(4)]],\n\
        constant uint      &base_slot [[buffer(5)]],\n\
        constant uint      &n_tok     [[buffer(6)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= kv_row * n_tok) return;\n\
    uint token = gid / kv_row;\n\
    uint j = gid % kv_row;\n\
    ulong o = (ulong)(base_slot + token) * kv_row + j;\n\
    k_ring[o] = k[gid];\n\
    v_ring[o] = v[gid];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_kv_store compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_kv_store", None)
            .map_err(|e| anyhow::anyhow!("qwen_kv_store lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_kv_store pipeline failed: {}", e))?;
        let _ = self.qwen_kv_store_pipeline.set(pso);
        Ok(self.qwen_kv_store_pipeline.get().unwrap())
    }

    /// Spec-decode verify attention: K queries over the resident KV ring in ONE
    /// dispatch. Threadgroup `(head, qi)` (2D grid, `dh` threads); query `qi` sits
    /// at position `pos+qi` and attends keys `0..=pos+qi` (causal). `q`/`out` are
    /// `[K*nh*dh]` (query-major). Same online-softmax math as `qwen_attn_decode`;
    /// K=1 is identical to it. GQA via `kvh = head / group`.
    /// K-query causal flash attention — the prefill attention kernel.
    ///
    /// Identical math and identical key ORDER to `ds4_kernel_qwen_attn_verify` (same online
    /// softmax, same t loop), but the per-key q·k dot is a `simd_sum` across 32 lanes instead
    /// of a threadgroup tree-reduction. The old kernel paid ~8 `threadgroup_barrier`s PER KEY;
    /// at a 256-row chunk against 1280 keys that is ~10k barriers per threadgroup, and it
    /// measured 21.6 ms/layer (~250 GFLOP/s) — 63% of all non-matmul prefill time and 6×
    /// slower than our matmuls. This is the K-query twin of `ds4_kernel_qwen_attn_flash`,
    /// which already served the K=1 decode path.
    ///
    /// One simdgroup per (query, head); lane `e` owns head-dim elements `e, e+32, ...`.
    /// Requires dh % 32 == 0.
    /// REGISTER-RESIDENT softmax attention: S stays in simdgroup fragments end to end.
    ///
    /// The `mma` kernel round-trips every key block through threadgroup memory —
    /// `simdgroup_store` the S fragments, run a scalar softmax over them, write P back as
    /// half, `simdgroup_load` P for the PV matmul — plus barriers on each side. Attention runs
    /// at ~2 TFLOPS against the GEMM's ~8, and that round trip is the structural difference.
    ///
    /// Here S is read in place via `thread_elements()`, the softmax reduces across the four
    /// lanes that hold a row with `simd_shuffle_xor(1)` and `(8)`, P is written directly into
    /// a `simdgroup_half8x8`, and the running (m, l) live in per-lane registers. ssh/psh/mst/
    /// lst/dsh all disappear, as do the barriers around them.
    ///
    /// ⚠ DEPENDS ON UNSPECIFIED LAYOUT. MSL does not define simdgroup_matrix storage; the
    /// mapping below is MEASURED on M1 Ultra by `tests/simdgroup_layout_probe.rs`, which
    /// asserts it and fails loudly elsewhere:
    ///     row = 4*((l>>4)&1) + ((l>>1)&3)
    ///     col = 4*((l>>3)&1) + 2*(l&1) + i        (i = 0,1)
    /// A row's lanes are {2r, 2r+1, 2r+8, 2r+9} — NOT consecutive, hence masks 1 and 8. The
    /// half8x8 layout was verified identical, which is what lets P be written in registers.
    pub(crate) fn ensure_qwen_attn_verify_mmar_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmar_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define QB 32u\n\
#define KB 32u\n\
kernel void ds4_kernel_qwen_attn_verify_mmar(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qblk = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint q0   = qblk * QB + sg * 8u;\n\
    const uint ndh  = dh / 8u;\n\
    /* MEASURED fragment layout (see simdgroup_layout_probe) */\n\
    const uint lrow = 4u * ((e >> 4) & 1u) + ((e >> 1) & 3u);\n\
    const uint lcol = 4u * ((e >> 3) & 1u) + 2u * (e & 1u);\n\
    const uint gq   = q0 + lrow;\n\
    const uint seq  = pos + gq + 1u;\n\
    threadgroup half qsh[QB * 128];\n\
    threadgroup half ksh[KB * 128];\n\
    threadgroup half vsh[KB * 128];\n\
    for (uint idx = tpitg; idx < QB * dh; idx += 128u) {\n\
        const uint qq = idx / dh;\n\
        const uint dd = idx % dh;\n\
        const uint g2 = qblk * QB + qq;\n\
        qsh[qq * dh + dd] = (g2 < kq) ? (half)q[(ulong)(g2 * nh + head) * dh + dd] : (half)0;\n\
    }\n\
    simdgroup_float8x8 acc_o[16];\n\
    for (uint i = 0u; i < ndh; i++) acc_o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    /* online-softmax state, per LANE (all 4 lanes of a row hold the same reduced values) */\n\
    float m_run = -INFINITY;\n\
    float l_run = 0.0f;\n\
    const uint qlast   = min(qblk * QB + QB - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += KB) {\n\
        const uint nt = min(KB, seq_max - t0);\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint idx = tpitg; idx < KB * dh; idx += 128u) {\n\
            const uint tl = idx / dh;\n\
            const uint dd = idx % dh;\n\
            if (tl < nt) {\n\
                const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh;\n\
                ksh[tl * dh + dd] = (half)kc[base + dd];\n\
                vsh[tl * dh + dd] = (half)vc[base + dd];\n\
            } else { ksh[tl * dh + dd] = (half)0; vsh[tl * dh + dd] = (half)0; }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* S = Q*K^T, kept in fragments */\n\
        simdgroup_float8x8 accs[4];\n\
        for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
            accs[kf] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            for (uint dc = 0u; dc < ndh; dc++) {\n\
                simdgroup_half8x8 qf, kf8;\n\
                simdgroup_load(qf, qsh + (sg * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_load(kf8, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, true);\n\
                simdgroup_multiply_accumulate(accs[kf], qf, kf8, accs[kf]);\n\
            }\n\
        }\n\
        /* --- softmax entirely in registers --- */\n\
        float sv[8];\n\
        float mpart = -INFINITY;\n\
        for (uint kf = 0u; kf < 4u; kf++) {\n\
            auto el = accs[kf].thread_elements();\n\
            for (uint i = 0u; i < 2u; i++) {\n\
                const uint key = t0 + kf * 8u + lcol + i;\n\
                const bool ok = (gq < kq) && (key < seq) && (key < t0 + nt);\n\
                const float v = ok ? ((float)el[i]) * scale : -INFINITY;\n\
                sv[kf * 2u + i] = v;\n\
                mpart = max(mpart, v);\n\
            }\n\
        }\n\
        /* a row lives on lanes {b, b^1, b^8, b^9} */\n\
        mpart = max(mpart, simd_shuffle_xor(mpart, 1u));\n\
        mpart = max(mpart, simd_shuffle_xor(mpart, 8u));\n\
        const float m_new = max(m_run, mpart);\n\
        const float corr  = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);\n\
        float lpart = 0.0f;\n\
        /* Zero-init before touching thread_elements(): only 2 slots per lane are this\n\
           lane's, but the fragment's storage_type is wider, and writing a subset of an\n\
           UNINITIALIZED fragment leaves the rest as whatever the previous dispatch left in\n\
           those registers. That reads as correct in an isolated test on a fresh GPU and as\n\
           garbage in a real prefill behind thousands of dispatches. */\n\
        simdgroup_half8x8 ph[4];\n\
        for (uint kf = 0u; kf < 4u; kf++) ph[kf] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);\n\
        for (uint kf = 0u; kf < 4u; kf++) {\n\
            thread auto &pel = ph[kf].thread_elements();\n\
            for (uint i = 0u; i < 2u; i++) {\n\
                const float v = sv[kf * 2u + i];\n\
                const float pv = (v == -INFINITY) ? 0.0f : exp(v - m_new);\n\
                pel[i] = (half)pv;\n\
                lpart += pv;\n\
            }\n\
        }\n\
        lpart += simd_shuffle_xor(lpart, 1u);\n\
        lpart += simd_shuffle_xor(lpart, 8u);\n\
        m_run = m_new;\n\
        l_run = l_run * corr + lpart;\n\
        /* O = diag(corr) * O, diagonal built in registers */\n\
        simdgroup_half8x8 dmat = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);\n\
        {\n\
            thread auto &del = dmat.thread_elements();\n\
            for (uint i = 0u; i < 2u; i++)\n\
                del[i] = ((lcol + i) == lrow) ? (half)corr : (half)0;\n\
        }\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }\n\
        /* O += P * V */\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
                simdgroup_half8x8 vf;\n\
                simdgroup_load(vf, vsh + (kf * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_multiply_accumulate(acc_o[dc], ph[kf], vf, acc_o[dc]);\n\
            }\n\
        }\n\
    }\n\
    /* normalize by the running sum, diagonal again in registers */\n\
    simdgroup_half8x8 dinv = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);\n\
    {\n\
        const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;\n\
        thread auto &del = dinv.thread_elements();\n\
        for (uint i = 0u; i < 2u; i++)\n\
            del[i] = ((lcol + i) == lrow) ? (half)inv : (half)0;\n\
    }\n\
    for (uint dc = 0u; dc < ndh; dc++) {\n\
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
        simdgroup_multiply_accumulate(tmp, dinv, acc_o[dc], tmp);\n\
        if (q0 < kq)\n\
            simdgroup_store(tmp, out + (ulong)(q0 * nh + head) * dh + dc * 8u, (ulong)nh * dh, 0, false);\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmar compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmar", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmar lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmar pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmar_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmar_pipeline.get().unwrap())
    }

    /// DIAGNOSTIC: determine which (row, col) of a `simdgroup_float8x8` each lane holds.
    ///
    /// MSL leaves simdgroup_matrix storage layout UNSPECIFIED — you are meant to go through
    /// `simdgroup_load/store`. A register-resident softmax has to touch `thread_elements()`
    /// directly, so the layout must be established by measurement, not assumed. Loads a matrix
    /// whose element (r,c) = r*8+c, then each lane writes its own elements out, tagged by lane.
    pub(crate) fn ensure_simdgroup_layout_probe_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.simdgroup_layout_probe_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_simdgroup_layout_probe(\n\
        device float *out [[buffer(0)]],\n\
        uint e [[thread_index_in_simdgroup]]) {\n\
    threadgroup float src[64];\n\
    for (uint i = e; i < 64u; i += 32u) src[i] = (float)i;   /* (r,c) -> r*8+c */\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_float8x8 m;\n\
    simdgroup_load(m, src, 8, 0, false);\n\
    /* thread_elements() returns a reference to vec<float, N>, not a pointer. How many of\n\
       those slots are actually this lane's is ALSO unspecified — sample 4 and let the host\n\
       decide from the values. */\n\
    auto el = m.thread_elements();\n\
    out[e * 4u + 0u] = el[0];\n\
    out[e * 4u + 1u] = el[1];\n\
    out[e * 4u + 2u] = el[2];\n\
    out[e * 4u + 3u] = el[3];\n\
    /* Same probe for simdgroup_half8x8: a register-resident softmax must WRITE P into a\n\
       half fragment, so its layout has to be confirmed to match the float one. */\n\
    threadgroup half hsrc[64];\n\
    for (uint i = e; i < 64u; i += 32u) hsrc[i] = (half)i;\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 hm;\n\
    simdgroup_load(hm, hsrc, 8, 0, false);\n\
    auto hel = hm.thread_elements();\n\
    out[128u + e * 4u + 0u] = (float)hel[0];\n\
    out[128u + e * 4u + 1u] = (float)hel[1];\n\
    out[128u + e * 4u + 2u] = (float)hel[2];\n\
    out[128u + e * 4u + 3u] = (float)hel[3];\n\
    /* THE ONE THAT MATTERS: an ACCUMULATOR, not a loaded matrix. mmar reads the QK^T result\n\
       through thread_elements(); if multiply_accumulate lays its output out differently from\n\
       simdgroup_load, the mapping measured above is the wrong one to use. Build C = I * M so\n\
       C has the same known contents (element (r,c) = r*8+c) as the loaded case. */\n\
    threadgroup half ident[64];\n\
    for (uint i = e; i < 64u; i += 32u) ident[i] = (half)((i / 8u == i % 8u) ? 1 : 0);\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 im, mm2;\n\
    simdgroup_load(im, ident, 8, 0, false);\n\
    simdgroup_load(mm2, hsrc, 8, 0, false);\n\
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    simdgroup_multiply_accumulate(acc, im, mm2, acc);\n\
    auto ael = acc.thread_elements();\n\
    out[256u + e * 4u + 0u] = ael[0];\n\
    out[256u + e * 4u + 1u] = ael[1];\n\
    out[256u + e * 4u + 2u] = ael[2];\n\
    out[256u + e * 4u + 3u] = ael[3];\n\
    /* WRITE semantics: does `auto x = m.thread_elements(); x[i] = v;` take effect, or does\n\
       `auto` deduce a COPY of the storage vector so the write is discarded? Reads are fine\n\
       either way; a silently-dropped WRITE is what would leave P as zeros. */\n\
    threadgroup float wout[64];\n\
    simdgroup_float8x8 wm = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    auto wel = wm.thread_elements();          /* deduced by value? */\n\
    wel[0] = 7.0f; wel[1] = 7.0f;\n\
    simdgroup_store(wm, wout, 8, 0, false);\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    out[320u + e] = wout[e * 2u];             /* 7 if the write landed, 0 if dropped */\n\
    simdgroup_float8x8 wm2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    thread auto &wel2 = wm2.thread_elements();  /* explicit reference */\n\
    wel2[0] = 9.0f; wel2[1] = 9.0f;\n\
    simdgroup_store(wm2, wout, 8, 0, false);\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    out[352u + e] = wout[e * 2u];             /* 9 if the reference form works */\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("simdgroup_layout_probe compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_simdgroup_layout_probe", None)
            .map_err(|e| anyhow::anyhow!("simdgroup_layout_probe lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("simdgroup_layout_probe pipeline failed: {}", e))?;
        let _ = self.simdgroup_layout_probe_pipeline.set(pso);
        Ok(self.simdgroup_layout_probe_pipeline.get().unwrap())
    }

    /// simdgroup-MATRIX causal flash attention for PREFILL — QK^T and PV as 8×8 fragments.
    ///
    /// Q-blocking (the tiled kernel) removed the K/V bandwidth problem, leaving attention
    /// compute-bound at ~376 GFLOP/s on a scalar per-key inner loop — roughly 20× below what
    /// the same hardware does in our GEMMs. This applies the GEMM lesson to attention: the
    /// per-key `simd_sum` dot becomes `simdgroup_multiply_accumulate` over 8×8 tiles.
    ///
    /// Layout: threadgroup = 4 simdgroups (128 threads), ONE head, 32 queries (simdgroup `sg`
    /// owns queries `qblk*32 + sg*8 .. +8`). Keys are staged KB=32 at a time as half.
    /// S = Q·Kᵀ needs K transposed, which `simdgroup_load(..., transpose=true)` provides
    /// directly from the [key][dh] staging, so no separate transpose pass is needed.
    ///
    /// The online softmax rescale is the awkward part: O must be scaled by a PER-ROW
    /// correction each key block, which simdgroup matrices cannot do elementwise. Doing it
    /// as `O = diag(corr) · O` costs one simdgroup multiply per fragment instead of a
    /// store/scale/reload round trip through threadgroup memory.
    ///
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    pub(crate) fn ensure_qwen_attn_verify_mma16_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mma16_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define QB 32u\n\
#define KB 16u\n\
kernel void ds4_kernel_qwen_attn_verify_mma16(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qblk = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint q0   = qblk * QB + sg * 8u;   /* first query of this simdgroup */\n\
    const uint ndh  = dh / 8u;               /* head-dim fragments */\n\
    threadgroup half  qsh[QB * 128];\n\
    threadgroup half  ksh[KB * 128];\n\
    threadgroup half  vsh[KB * 128];\n\
    threadgroup float ssh[4 * 8 * KB];       /* S / P scratch, per simdgroup */\n\
    threadgroup half  psh[4 * 8 * KB];\n\
    threadgroup float mst[4 * 8];            /* running max per query */\n\
    threadgroup float lst[4 * 8];            /* running sum per query */\n\
    threadgroup half  dsh[4 * 64];           /* per-simdgroup diagonal matrix */\n\
    /* Stage Q for the whole threadgroup once. */\n\
    for (uint idx = tpitg; idx < QB * dh; idx += 128u) {\n\
        const uint qq = idx / dh;\n\
        const uint dd = idx % dh;\n\
        const uint gq = qblk * QB + qq;\n\
        qsh[qq * dh + dd] = (gq < kq) ? (half)q[(ulong)(gq * nh + head) * dh + dd] : (half)0;\n\
    }\n\
    if (e < 8u) { mst[sg * 8u + e] = -INFINITY; lst[sg * 8u + e] = 0.0f; }\n\
    simdgroup_float8x8 acc_o[16];\n\
    for (uint i = 0u; i < ndh; i++) acc_o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    const uint qlast   = min(qblk * QB + QB - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += KB) {\n\
        const uint nt = min(KB, seq_max - t0);\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* VECTORIZED staging: one float4 load + one half4 store per 4 elements instead of\n\
           four scalar load/convert/store triples. Same addresses, same coalescing (adjacent\n\
           threads still take adjacent 16-byte chunks) — only the instruction count changes.\n\
           K/V staging is ~16% of attention BANDWIDTH but ~192 scalar ops per thread per key\n\
           block against ~144 matrix instructions, so it may be INSTRUCTION-bound. */\n\
        for (uint i4 = tpitg; i4 < (KB * dh) / 4u; i4 += 128u) {\n\
            const uint e0 = i4 * 4u;\n\
            const uint tl = e0 / dh;\n\
            const uint dd = e0 % dh;\n\
            threadgroup half *kdst = ksh + tl * dh + dd;\n\
            threadgroup half *vdst = vsh + tl * dh + dd;\n\
            if (tl < nt) {\n\
                const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh + dd;\n\
                const float4 k4 = *((device const float4 *)(kc + base));\n\
                const float4 v4 = *((device const float4 *)(vc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);\n\
                *((threadgroup half4 *)vdst) = half4((half)v4.x, (half)v4.y, (half)v4.z, (half)v4.w);\n\
            } else {\n\
                *((threadgroup half4 *)kdst) = half4(0.0h);\n\
                *((threadgroup half4 *)vdst) = half4(0.0h);\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* S = Q * K^T : 4 key-fragments of 8, accumulated over head-dim fragments. */\n\
        for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            for (uint dc = 0u; dc < ndh; dc++) {\n\
                simdgroup_half8x8 qf, kf8;\n\
                simdgroup_load(qf, qsh + (sg * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_load(kf8, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, true);\n\
                simdgroup_multiply_accumulate(acc_s, qf, kf8, acc_s);\n\
            }\n\
            simdgroup_store(acc_s, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* Online softmax over this key block, across ALL 32 lanes: 4 lanes per query row,\n\
           8 keys each, combined with simd shuffles. The first version ran this on 8 lanes\n\
           (one per row) with 24 idle while each walked all 32 keys serially — the matrix ops\n\
           around it are fast, so that scalar phase was the limiter. */\n\
        {\n\
            const uint r    = e >> 2;          /* query row 0..7   */\n\
            const uint part = e & 3u;          /* key quarter 0..3 */\n\
            const uint c0   = part * (KB / 4u);\n\
            const uint gq   = q0 + r;\n\
            const uint seq  = pos + gq + 1u;\n\
            threadgroup float *srow = ssh + sg * 8u * KB + r * KB;\n\
            const float m_old = mst[sg * 8u + r];\n\
            float mpart = m_old;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const bool ok = (gq < kq) && (c < nt) && (t0 + c < seq);\n\
                const float v = ok ? srow[c] * scale : -INFINITY;\n\
                srow[c] = v;\n\
                mpart = max(mpart, v);\n\
            }\n\
            /* reduce max across the 4 lanes owning this row (lanes r*4 .. r*4+3) */\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 1u));\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 2u));\n\
            const float m_new = mpart;\n\
            float lpart = 0.0f;\n\
            threadgroup half *prow = psh + sg * 8u * KB + r * KB;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const float sv = srow[c];\n\
                const float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);\n\
                prow[c] = (half)pv;\n\
                lpart += pv;\n\
            }\n\
            lpart += simd_shuffle_xor(lpart, 1u);\n\
            lpart += simd_shuffle_xor(lpart, 2u);\n\
            const float corr = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);\n\
            if (part == 0u) {\n\
                mst[sg * 8u + r] = m_new;\n\
                lst[sg * 8u + r] = lst[sg * 8u + r] * corr + lpart;\n\
                for (uint c = 0u; c < 8u; c++)\n\
                    dsh[sg * 64u + r * 8u + c] = (half)((c == r) ? corr : 0.0f);\n\
            }\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* O = diag(corr) * O  — per-row rescale as ONE matrix multiply per fragment. */\n\
        simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }\n\
        /* O += P * V */\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
                simdgroup_half8x8 pf, vf;\n\
                simdgroup_load(pf, psh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
                simdgroup_load(vf, vsh + (kf * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_multiply_accumulate(acc_o[dc], pf, vf, acc_o[dc]);\n\
            }\n\
        }\n\
    }\n\
    /* Normalize by the running sum, again as a diagonal multiply. */\n\
    if (e < 8u) {\n\
        const float l = lst[sg * 8u + e];\n\
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
        for (uint c = 0u; c < 8u; c++) dsh[sg * 64u + e * 8u + c] = (half)((c == e) ? inv : 0.0f);\n\
    }\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 dinv;\n\
    simdgroup_load(dinv, dsh + sg * 64u, 8, 0, false);\n\
    for (uint dc = 0u; dc < ndh; dc++) {\n\
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
        simdgroup_multiply_accumulate(tmp, dinv, acc_o[dc], tmp);\n\
        if (q0 < kq)\n\
            simdgroup_store(tmp, out + (ulong)(q0 * nh + head) * dh + dc * 8u, (ulong)nh * dh, 0, false);\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mma16 compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_mma16", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mma16 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mma16 pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mma16_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mma16_pipeline.get().unwrap())
    }

    /// simdgroup-MATRIX causal flash attention for PREFILL — QK^T and PV as 8×8 fragments.
    ///
    /// Q-blocking (the tiled kernel) removed the K/V bandwidth problem, leaving attention
    /// compute-bound at ~376 GFLOP/s on a scalar per-key inner loop — roughly 20× below what
    /// the same hardware does in our GEMMs. This applies the GEMM lesson to attention: the
    /// per-key `simd_sum` dot becomes `simdgroup_multiply_accumulate` over 8×8 tiles.
    ///
    /// Layout: threadgroup = 4 simdgroups (128 threads), ONE head, 32 queries (simdgroup `sg`
    /// owns queries `qblk*32 + sg*8 .. +8`). Keys are staged KB=32 at a time as half.
    /// S = Q·Kᵀ needs K transposed, which `simdgroup_load(..., transpose=true)` provides
    /// directly from the [key][dh] staging, so no separate transpose pass is needed.
    ///
    /// The online softmax rescale is the awkward part: O must be scaled by a PER-ROW
    /// correction each key block, which simdgroup matrices cannot do elementwise. Doing it
    /// as `O = diag(corr) · O` costs one simdgroup multiply per fragment instead of a
    /// store/scale/reload round trip through threadgroup memory.
    ///
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    pub(crate) fn ensure_qwen_attn_verify_mmaq_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmaq_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define QB 16u\n\
#define KB 32u\n\
kernel void ds4_kernel_qwen_attn_verify_mmaq(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qblk = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint q0   = qblk * QB + sg * 8u;   /* first query of this simdgroup */\n\
    const uint ndh  = dh / 8u;               /* head-dim fragments */\n\
    threadgroup half  qsh[QB * 128];\n\
    threadgroup half  ksh[KB * 128];\n\
    threadgroup float ssh[2 * 8 * KB];       /* S / P scratch, per simdgroup */\n\

    threadgroup float mst[2 * 8];            /* running max per query */\n\
    threadgroup float lst[2 * 8];            /* running sum per query */\n\
    threadgroup half  dsh[2 * 64];           /* per-simdgroup diagonal matrix */\n\
    /* Stage Q for the whole threadgroup once. */\n\
    for (uint idx = tpitg; idx < QB * dh; idx += 64u) {\n\
        const uint qq = idx / dh;\n\
        const uint dd = idx % dh;\n\
        const uint gq = qblk * QB + qq;\n\
        qsh[qq * dh + dd] = (gq < kq) ? (half)q[(ulong)(gq * nh + head) * dh + dd] : (half)0;\n\
    }\n\
    if (e < 8u) { mst[sg * 8u + e] = -INFINITY; lst[sg * 8u + e] = 0.0f; }\n\
    simdgroup_float8x8 acc_o[16];\n\
    for (uint i = 0u; i < ndh; i++) acc_o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    const uint qlast   = min(qblk * QB + QB - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += KB) {\n\
        const uint nt = min(KB, seq_max - t0);\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* VECTORIZED staging: one float4 load + one half4 store per 4 elements instead of\n\
           four scalar load/convert/store triples. Same addresses, same coalescing (adjacent\n\
           threads still take adjacent 16-byte chunks) — only the instruction count changes.\n\
           K/V staging is ~16% of attention BANDWIDTH but ~192 scalar ops per thread per key\n\
           block against ~144 matrix instructions, so it may be INSTRUCTION-bound. */\n\
        for (uint i4 = tpitg; i4 < (KB * dh) / 4u; i4 += 64u) {\n\
            const uint e0 = i4 * 4u;\n\
            const uint tl = e0 / dh;\n\
            const uint dd = e0 % dh;\n\
            threadgroup half *kdst = ksh + tl * dh + dd;\n\
            if (tl < nt) {\n\
                const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh + dd;\n\
                const float4 k4 = *((device const float4 *)(kc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);\n\
            } else {\n\
                *((threadgroup half4 *)kdst) = half4(0.0h);\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* S = Q * K^T : 4 key-fragments of 8, accumulated over head-dim fragments. */\n\
        for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            for (uint dc = 0u; dc < ndh; dc++) {\n\
                simdgroup_half8x8 qf, kf8;\n\
                simdgroup_load(qf, qsh + (sg * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_load(kf8, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, true);\n\
                simdgroup_multiply_accumulate(acc_s, qf, kf8, acc_s);\n\
            }\n\
            simdgroup_store(acc_s, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* Online softmax over this key block, across ALL 32 lanes: 4 lanes per query row,\n\
           8 keys each, combined with simd shuffles. The first version ran this on 8 lanes\n\
           (one per row) with 24 idle while each walked all 32 keys serially — the matrix ops\n\
           around it are fast, so that scalar phase was the limiter. */\n\
        {\n\
            const uint r    = e >> 2;          /* query row 0..7   */\n\
            const uint part = e & 3u;          /* key quarter 0..3 */\n\
            const uint c0   = part * (KB / 4u);\n\
            const uint gq   = q0 + r;\n\
            const uint seq  = pos + gq + 1u;\n\
            threadgroup float *srow = ssh + sg * 8u * KB + r * KB;\n\
            const float m_old = mst[sg * 8u + r];\n\
            float mpart = m_old;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const bool ok = (gq < kq) && (c < nt) && (t0 + c < seq);\n\
                const float v = ok ? srow[c] * scale : -INFINITY;\n\
                srow[c] = v;\n\
                mpart = max(mpart, v);\n\
            }\n\
            /* reduce max across the 4 lanes owning this row (lanes r*4 .. r*4+3) */\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 1u));\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 2u));\n\
            const float m_new = mpart;\n\
            float lpart = 0.0f;\n\
            threadgroup float *prow = ssh + sg * 8u * KB + r * KB;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const float sv = srow[c];\n\
                const float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);\n\
                prow[c] = pv;\n\
                lpart += pv;\n\
            }\n\
            lpart += simd_shuffle_xor(lpart, 1u);\n\
            lpart += simd_shuffle_xor(lpart, 2u);\n\
            const float corr = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);\n\
            if (part == 0u) {\n\
                mst[sg * 8u + r] = m_new;\n\
                lst[sg * 8u + r] = lst[sg * 8u + r] * corr + lpart;\n\
                for (uint c = 0u; c < 8u; c++)\n\
                    dsh[sg * 64u + r * 8u + c] = (half)((c == r) ? corr : 0.0f);\n\
            }\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* O = diag(corr) * O  — per-row rescale as ONE matrix multiply per fragment. */\n\
        simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }\n\
        /* O += P * V */\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
                /* FLOAT fragments: P is already float, V comes STRAIGHT FROM THE f32 RING\n\
                   (stride kv_row) — no vsh, no half conversion, 8 KB of threadgroup memory\n\
                   freed for a larger key block. */\n\
                simdgroup_float8x8 pf, vf;\n\
                simdgroup_load(pf, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
                const ulong vbase = (ulong)(t0 + kf * 8u) * kv_row + (ulong)kvh * dh + dc * 8u;\n\
                simdgroup_load(vf, vc + vbase, kv_row, 0, false);\n\
                simdgroup_multiply_accumulate(acc_o[dc], pf, vf, acc_o[dc]);\n\
            }\n\
        }\n\
    }\n\
    /* Normalize by the running sum, again as a diagonal multiply. */\n\
    if (e < 8u) {\n\
        const float l = lst[sg * 8u + e];\n\
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
        for (uint c = 0u; c < 8u; c++) dsh[sg * 64u + e * 8u + c] = (half)((c == e) ? inv : 0.0f);\n\
    }\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 dinv;\n\
    simdgroup_load(dinv, dsh + sg * 64u, 8, 0, false);\n\
    for (uint dc = 0u; dc < ndh; dc++) {\n\
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
        simdgroup_multiply_accumulate(tmp, dinv, acc_o[dc], tmp);\n\
        if (q0 < kq)\n\
            simdgroup_store(tmp, out + (ulong)(q0 * nh + head) * dh + dc * 8u, (ulong)nh * dh, 0, false);\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmaq compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmaq", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmaq lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmaq pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmaq_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmaq_pipeline.get().unwrap())
    }

    /// Q-blocked, K/V-tiled causal flash attention for PREFILL — the remaining prefill lever.
    ///
    /// The per-query kernels (tree and simd_sum alike) are BANDWIDTH-bound, not barrier-bound:
    /// every (query, head) threadgroup streams the entire K/V ring, so a 256-row chunk at 32
    /// heads moves ~10.7 GB per layer, ≈13 ms at ~800 GB/s — which is what they measured.
    /// Switching the dot product to simd_sum only bought 1.2×. Here BQ=8 queries of one head
    /// share a staged K/V tile, cutting that traffic 8×.
    ///
    /// Threadgroup = 8 simdgroups (256 threads); simdgroup `sg` owns query `qblock*8+sg`,
    /// lane `e` owns head-dim elements `e, e+32, ...`. Keys are staged BK=16 at a time, so
    /// the two barriers per tile amortize over 16 keys instead of costing 8 per key.
    /// Causality is per-query (`seq = pos + qi + 1`), so queries in a block mask independently.
    /// Requires dh % 32 == 0 and dh <= 256.
    /// simdgroup-MATRIX causal flash attention for PREFILL — QK^T and PV as 8×8 fragments.
    ///
    /// Q-blocking (the tiled kernel) removed the K/V bandwidth problem, leaving attention
    /// compute-bound at ~376 GFLOP/s on a scalar per-key inner loop — roughly 20× below what
    /// the same hardware does in our GEMMs. This applies the GEMM lesson to attention: the
    /// per-key `simd_sum` dot becomes `simdgroup_multiply_accumulate` over 8×8 tiles.
    ///
    /// Layout: threadgroup = 4 simdgroups (128 threads), ONE head, 32 queries (simdgroup `sg`
    /// owns queries `qblk*32 + sg*8 .. +8`). Keys are staged KB=32 at a time as half.
    /// S = Q·Kᵀ needs K transposed, which `simdgroup_load(..., transpose=true)` provides
    /// directly from the [key][dh] staging, so no separate transpose pass is needed.
    ///
    /// The online softmax rescale is the awkward part: O must be scaled by a PER-ROW
    /// correction each key block, which simdgroup matrices cannot do elementwise. Doing it
    /// as `O = diag(corr) · O` costs one simdgroup multiply per fragment instead of a
    /// store/scale/reload round trip through threadgroup memory.
    ///
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    pub(crate) fn ensure_qwen_attn_verify_mmaw_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmaw_pipeline.get() {
            return Ok(p);
        }
        let src = ATTN_MMAW_TMPL
            .replace("{SUFFIX}", "")
            .replace("{KTYPE}", "float")
            .replace("{SOFTMAX}", SOFTMAX_REAL)
            .replace("{PVUNROLL}", "")
            .replace("{PVBLOCK}", PV_REAL)
            .replace("{DCQK}", "ndh")
            .replace("{DCPV}", "ndh")
            .replace("{KTRANS}", "true")
            .replace("{PEXPR}", "exp(sv - m_new)")
            .replace("{RESCALE}", "simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }")
            .replace(
                "{KLOAD}",
                "const float4 k4 = *((device const float4 *)(kc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);",
            )
            .replace(
                "{VLOAD}",
                "simdgroup_load(vf, vc + vbase, kv_row, 0, false);",
            );
        // A missed placeholder must fail LOUDLY: one silently produced a wrong kernel. Check the
        // PLACEHOLDER TOKENS, not a bare '{' — MSL is full of braces (the first version of this
        // guard fired on every kernel).
        for ph in [
            "{SUFFIX}",
            "{KTYPE}",
            "{KLOAD}",
            "{VLOAD}",
            "{KTRANS}",
            "{PEXPR}",
            "{RESCALE}",
            "{DCQK}",
            "{DCPV}",
            "{SOFTMAX}",
            "{PVBLOCK}",
            "{PVUNROLL}",
        ] {
            anyhow::ensure!(
                !src.contains(ph),
                "qwen_attn_verify_mmaw: unsubstituted template placeholder {ph}"
            );
        }
        let src = src.as_str();
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmaw compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmaw", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmaw lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmaw pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmaw_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmaw_pipeline.get().unwrap())
    }

    /// ⚠⚠ TIMING PROBES — ALL PRODUCE WRONG VALUES. Never reachable except via
    /// `DS4_QWEN_ATTN_PROBE=<name>`. Each ablates ONE phase of the attention kernel while
    /// leaving the surrounding data flow intact, so nothing is dead-code eliminated:
    ///
    ///   ktrans  — the K fragment load drops `transpose=true`. Same instruction count; isolates
    ///             the cost of the TRANSPOSED simdgroup_load in the QK^T inner loop.
    ///   pexp    — the online softmax keeps every load, store, shuffle and the running max/sum,
    ///             but drops the exp(). Isolates the transcendental.
    ///   rescale — drops the diag(corr) * O correction, which costs ndh=16 simdgroup matmuls
    ///             PER KEY BLOCK purely for online-softmax bookkeeping. acc_o is still consumed.
    ///
    /// Numbers from these are PHASE SHARES, not candidate speedups: removing a phase entirely is
    /// an upper bound on what optimising it could ever be worth.
    pub(crate) fn ensure_qwen_attn_probe_pipeline(
        &self,
        name: &str,
    ) -> Result<metal::ComputePipelineState> {
        if let Ok(g) = self.qwen_attn_probe_pipelines.lock() {
            if let Some(p) = g.get(name) {
                return Ok(p.clone());
            }
        }
        // Real newlines: MSL wants newlines, and the \n\ continuation form used by the
        // template literal produces literal backslashes when nested here.
        // Probes must match the CURRENT DEFAULT, which SKIPS the rescale when corr==1. Using the
        // unconditional rescale here made every probe carry back ~25% of cost the baseline no
        // longer pays, and the budget came out NEGATIVE. When the default moves, move the probes.
        let rescale_real = "if (!rsk) {
        simdgroup_half8x8 dmat;
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);
        for (uint dc = 0u; dc < ndh; dc++) {
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);
            acc_o[dc] = tmp;
        }
        }";
        let real_kload = "const float4 k4 = *((device const float4 *)(kc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);";
        // (ktrans, pexpr, rescale, dcqk, dcpv, kload)
        //   qkt/pv    cut the head-dim loop to ONE fragment of 16, so the delta is 15/16 of that
        //             phase; the caller scales by 16/15. Everything downstream still runs.
        //   kstage    keeps the threadgroup WRITE but drops the device read+convert, isolating
        //             the K staging load rather than the store.
        // "sm" guts the whole scalar softmax phase: no per-key scale/mask loop, no max or sum
        // reduction, no shuffles, no dsh write. ssh keeps the S values from QK^T so PV still has
        // real data to consume and nothing downstream is eliminated.
        let sm_gutted = "if (e < 8u) { mst[sg * 8u + e] = 0.0f; lst[sg * 8u + e] = 1.0f; }
        bool rsk = true;";
        // "pvhalf" runs the SAME NUMBER of PV matmuls with HALF fragments instead of f32.
        // Values are wrong (both operands come from ksh at offset addresses, which also stops
        // the compiler CSE-ing the two loads), but the instruction mix is what is being tested:
        // f32xf32 simdgroup matmul is believed to be HALF RATE vs f16xf16 on Apple GPUs, and PV
        // is 47% of attention. A win here justifies staging P as half + an f16 V ring; a null
        // result kills that refactor before it is written.
        let pv_half = "simdgroup_half8x8 pf, vf;
                simdgroup_load(pf, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, false);
                simdgroup_load(vf, ksh + (kf * 8u) * dh + ((dc + 1u) % ndh) * 8u, dh, 0, false);";
        // "pvunroll" is NOT a wrong-valued ablation: it is the real kernel with the PV loop
        // force-unrolled. PV indexes acc_o[dc] -- a 16-element array of simdgroup matrices -- by
        // the loop variable, and an un-unrolled indexed register array spills to memory. QK^T has
        // no such indexing (acc_s is a single matrix), which would explain why PV costs 1.34x
        // more for identical FLOPs.
        let (ktrans, pexpr, rescale, dcqk, dcpv, kload, softmax, pvblock, pvunroll) = match name {
            "ktrans" => (
                "false",
                "exp(sv - m_new)",
                rescale_real,
                "ndh",
                "ndh",
                real_kload,
                SOFTMAX_REAL,
                PV_REAL,
                "",
            ),
            "pexp" => (
                "true",
                "(1.0f - (sv - m_new))",
                rescale_real,
                "ndh",
                "ndh",
                real_kload,
                SOFTMAX_REAL,
                PV_REAL,
                "",
            ),
            "rescale" => (
                "true",
                "exp(sv - m_new)",
                "",
                "ndh",
                "ndh",
                real_kload,
                SOFTMAX_REAL,
                PV_REAL,
                "",
            ),
            "qkt" => (
                "true",
                "exp(sv - m_new)",
                rescale_real,
                "1u",
                "ndh",
                real_kload,
                SOFTMAX_REAL,
                PV_REAL,
                "",
            ),
            "pv" => (
                "true",
                "exp(sv - m_new)",
                rescale_real,
                "ndh",
                "1u",
                real_kload,
                SOFTMAX_REAL,
                PV_REAL,
                "",
            ),
            "kstage" => (
                "true",
                "exp(sv - m_new)",
                rescale_real,
                "ndh",
                "ndh",
                "*((threadgroup half4 *)kdst) = half4(0.0h);",
                SOFTMAX_REAL,
                PV_REAL,
                "",
            ),
            "sm" => (
                "true",
                "exp(sv - m_new)",
                rescale_real,
                "ndh",
                "ndh",
                real_kload,
                sm_gutted,
                PV_REAL,
                "",
            ),
            "pvhalf" => (
                "true",
                "exp(sv - m_new)",
                rescale_real,
                "ndh",
                "ndh",
                real_kload,
                SOFTMAX_REAL,
                pv_half,
                "",
            ),
            "pvunroll" => (
                "true",
                "exp(sv - m_new)",
                rescale_real,
                "ndh",
                "ndh",
                real_kload,
                SOFTMAX_REAL,
                PV_REAL,
                "#pragma clang loop unroll(full)",
            ),
            _ => anyhow::bail!("unknown attn probe {name}"),
        };
        let src = ATTN_MMAW_TMPL
            .replace("{SUFFIX}", &format!("_p{name}"))
            .replace("{KTYPE}", "float")
            .replace("{SOFTMAX}", softmax)
            .replace("{PVUNROLL}", pvunroll)
            .replace("{PVBLOCK}", pvblock)
            .replace("{DCQK}", dcqk)
            .replace("{DCPV}", dcpv)
            .replace("{KTRANS}", ktrans)
            .replace("{PEXPR}", pexpr)
            .replace("{RESCALE}", rescale)
            .replace("{KLOAD}", kload)
            .replace(
                "{VLOAD}",
                "simdgroup_load(vf, vc + vbase, kv_row, 0, false);",
            );
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("attn probe {name} compile failed: {}", e))?;
        let f = lib
            .get_function(&format!("ds4_kernel_qwen_attn_verify_mmaw_p{name}"), None)
            .map_err(|e| anyhow::anyhow!("attn probe {name} lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("attn probe {name} pipeline failed: {}", e))?;
        if let Ok(mut g) = self.qwen_attn_probe_pipelines.lock() {
            g.insert(name.to_string(), pso.clone());
        }
        Ok(pso)
    }

    /// ⚠⚠ TIMING PROBE ONLY — PRODUCES WRONG VALUES. NEVER SELECTABLE IN PRODUCTION.
    ///
    /// Isolates the cost of the STRIDED DEVICE V LOAD. `mmaw` reads V straight from the f32 ring
    /// with `simdgroup_load(..., kv_row, ...)` — 8 rows separated by kv_row*4 = 4 KB — to free the
    /// threadgroup memory QB=64 needs. ggml stages V into threadgroup memory instead. This variant
    /// loads the V fragment from THREADGROUP memory (ssh) instead of the ring, keeping the matmul
    /// work identical and changing only where the fragment comes from, so the delta is the load.
    ///
    /// Two traps deliberately avoided:
    ///   * The PV matmul still runs and still feeds acc_o, so nothing is dead-code eliminated —
    ///     the earlier fake 1.55-1.91x came from exactly that.
    ///   * The probe address is OFFSET from the `pf` load so the compiler cannot CSE the two
    ///     fragment loads into one and hand back a fake halving.
    pub(crate) fn ensure_qwen_attn_verify_mmaw_vprobe_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmaw_vprobe_pipeline.get() {
            return Ok(p);
        }
        let src = ATTN_MMAW_TMPL
            .replace("{SUFFIX}", "_vprobe")
            .replace("{KTYPE}", "float")
            .replace("{SOFTMAX}", SOFTMAX_REAL)
            .replace("{PVUNROLL}", "")
            .replace("{PVBLOCK}", PV_REAL)
            .replace("{DCQK}", "ndh")
            .replace("{DCPV}", "ndh")
            .replace("{KTRANS}", "true")
            .replace("{PEXPR}", "exp(sv - m_new)")
            .replace("{RESCALE}", "simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }")
            .replace(
                "{KLOAD}",
                "const float4 k4 = *((device const float4 *)(kc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);",
            )
            .replace(
                "{VLOAD}",
                "simdgroup_load(vf, ssh + sg * 8u * KB + ((kf + 1u) % (KB / 8u)) * 8u, KB, 0, false);",
            );
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_vprobe compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmaw_vprobe", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_vprobe lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_vprobe pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmaw_vprobe_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmaw_vprobe_pipeline.get().unwrap())
    }

    /// mmaw with an **f16 K ring**: same body, K loaded as half4 with no conversion.
    /// Bit-identical by construction (K was always staged to half); halves K bytes and drops a
    /// convert per 4 elements. V still comes from the f32 ring.
    pub(crate) fn ensure_qwen_attn_verify_mmaw_kf16_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmaw_kf16_pipeline.get() {
            return Ok(p);
        }
        let src = ATTN_MMAW_TMPL
            .replace("{SUFFIX}", "_kf16")
            .replace("{KTYPE}", "half")
            .replace("{SOFTMAX}", SOFTMAX_REAL)
            .replace("{PVUNROLL}", "")
            .replace("{PVBLOCK}", PV_REAL)
            .replace("{DCQK}", "ndh")
            .replace("{DCPV}", "ndh")
            .replace("{KTRANS}", "true")
            .replace("{PEXPR}", "exp(sv - m_new)")
            .replace(
                "{RESCALE}",
                "simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }",
            )
            .replace(
                "{KLOAD}",
                "*((threadgroup half4 *)kdst) = *((device const half4 *)(kc + base));",
            )
            .replace(
                "{VLOAD}",
                "simdgroup_load(vf, vc + vbase, kv_row, 0, false);",
            );
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_kf16 compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmaw_kf16", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_kf16 lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_kf16 pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmaw_kf16_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmaw_kf16_pipeline.get().unwrap())
    }

    /// mmaw with the **O-rescale skipped when corr == 1**.
    ///
    /// `O = diag(corr)*O` is online-softmax bookkeeping that costs ndh=16 simdgroup matmuls PER
    /// KEY BLOCK, measured at **24-27% of attention time** by ablation — the largest single
    /// phase. It is only needed when a key block raised the running max. After the first few
    /// blocks it usually does not, so the multiply is an identity.
    ///
    /// BIT-IDENTICAL for finite values: diag(1)*O computes O[r][c]*1 + 0*(...) = O[r][c] exactly.
    /// ⚠ One theoretical exception: an acc_o element of -0.0 becomes +0.0 through the identity
    /// matmul (-0.0 + 0.0 = +0.0), so skipping PRESERVES -0.0 where the multiply would have
    /// cleared its sign. That is the one case where "bit-identical" could fail, and it cannot
    /// change any downstream magnitude.
    pub(crate) fn ensure_qwen_attn_verify_mmaw_rskip_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmaw_rskip_pipeline.get() {
            return Ok(p);
        }
        let guarded = "if (!rsk) {
        simdgroup_half8x8 dmat;
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);
        for (uint dc = 0u; dc < ndh; dc++) {
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);
            acc_o[dc] = tmp;
        }
        }";
        let src = ATTN_MMAW_TMPL
            .replace("{SUFFIX}", "_rskip")
            .replace("{KTYPE}", "float")
            .replace("{SOFTMAX}", SOFTMAX_REAL)
            .replace("{PVUNROLL}", "")
            .replace("{PVBLOCK}", PV_REAL)
            .replace("{DCQK}", "ndh")
            .replace("{DCPV}", "ndh")
            .replace("{KTRANS}", "true")
            .replace("{PEXPR}", "exp(sv - m_new)")
            .replace("{RESCALE}", guarded)
            .replace(
                "{KLOAD}",
                "const float4 k4 = *((device const float4 *)(kc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);",
            )
            .replace("{VLOAD}", "simdgroup_load(vf, vc + vbase, kv_row, 0, false);");
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(&src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_rskip compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmaw_rskip", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_rskip lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("qwen_attn_mmaw_rskip pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmaw_rskip_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmaw_rskip_pipeline.get().unwrap())
    }

    /// Q-blocked, K/V-tiled causal flash attention for PREFILL — the remaining prefill lever.
    ///
    /// The per-query kernels (tree and simd_sum alike) are BANDWIDTH-bound, not barrier-bound:
    /// every (query, head) threadgroup streams the entire K/V ring, so a 256-row chunk at 32
    /// heads moves ~10.7 GB per layer, ≈13 ms at ~800 GB/s — which is what they measured.
    /// Switching the dot product to simd_sum only bought 1.2×. Here BQ=8 queries of one head
    /// share a staged K/V tile, cutting that traffic 8×.
    ///
    /// Threadgroup = 8 simdgroups (256 threads); simdgroup `sg` owns query `qblock*8+sg`,
    /// lane `e` owns head-dim elements `e, e+32, ...`. Keys are staged BK=16 at a time, so
    /// the two barriers per tile amortize over 16 keys instead of costing 8 per key.
    /// Causality is per-query (`seq = pos + qi + 1`), so queries in a block mask independently.
    /// Requires dh % 32 == 0 and dh <= 256.
    /// simdgroup-MATRIX causal flash attention for PREFILL — QK^T and PV as 8×8 fragments.
    ///
    /// Q-blocking (the tiled kernel) removed the K/V bandwidth problem, leaving attention
    /// compute-bound at ~376 GFLOP/s on a scalar per-key inner loop — roughly 20× below what
    /// the same hardware does in our GEMMs. This applies the GEMM lesson to attention: the
    /// per-key `simd_sum` dot becomes `simdgroup_multiply_accumulate` over 8×8 tiles.
    ///
    /// Layout: threadgroup = 4 simdgroups (128 threads), ONE head, 32 queries (simdgroup `sg`
    /// owns queries `qblk*32 + sg*8 .. +8`). Keys are staged KB=32 at a time as half.
    /// S = Q·Kᵀ needs K transposed, which `simdgroup_load(..., transpose=true)` provides
    /// directly from the [key][dh] staging, so no separate transpose pass is needed.
    ///
    /// The online softmax rescale is the awkward part: O must be scaled by a PER-ROW
    /// correction each key block, which simdgroup matrices cannot do elementwise. Doing it
    /// as `O = diag(corr) · O` costs one simdgroup multiply per fragment instead of a
    /// store/scale/reload round trip through threadgroup memory.
    ///
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    pub(crate) fn ensure_qwen_attn_verify_mmav_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mmav_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define QB 32u\n\
#define KB 56u\n\
kernel void ds4_kernel_qwen_attn_verify_mmav(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qblk = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint q0   = qblk * QB + sg * 8u;   /* first query of this simdgroup */\n\
    const uint ndh  = dh / 8u;               /* head-dim fragments */\n\
    threadgroup half  qsh[QB * 128];\n\
    threadgroup half  ksh[KB * 128];\n\
    threadgroup float ssh[4 * 8 * KB];       /* S / P scratch, per simdgroup */\n\

    threadgroup float mst[4 * 8];            /* running max per query */\n\
    threadgroup float lst[4 * 8];            /* running sum per query */\n\
    threadgroup half  dsh[4 * 64];           /* per-simdgroup diagonal matrix */\n\
    /* Stage Q for the whole threadgroup once. */\n\
    for (uint idx = tpitg; idx < QB * dh; idx += 128u) {\n\
        const uint qq = idx / dh;\n\
        const uint dd = idx % dh;\n\
        const uint gq = qblk * QB + qq;\n\
        qsh[qq * dh + dd] = (gq < kq) ? (half)q[(ulong)(gq * nh + head) * dh + dd] : (half)0;\n\
    }\n\
    if (e < 8u) { mst[sg * 8u + e] = -INFINITY; lst[sg * 8u + e] = 0.0f; }\n\
    simdgroup_float8x8 acc_o[16];\n\
    for (uint i = 0u; i < ndh; i++) acc_o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    const uint qlast   = min(qblk * QB + QB - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += KB) {\n\
        const uint nt = min(KB, seq_max - t0);\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* VECTORIZED staging: one float4 load + one half4 store per 4 elements instead of\n\
           four scalar load/convert/store triples. Same addresses, same coalescing (adjacent\n\
           threads still take adjacent 16-byte chunks) — only the instruction count changes.\n\
           K/V staging is ~16% of attention BANDWIDTH but ~192 scalar ops per thread per key\n\
           block against ~144 matrix instructions, so it may be INSTRUCTION-bound. */\n\
        for (uint i4 = tpitg; i4 < (KB * dh) / 4u; i4 += 128u) {\n\
            const uint e0 = i4 * 4u;\n\
            const uint tl = e0 / dh;\n\
            const uint dd = e0 % dh;\n\
            threadgroup half *kdst = ksh + tl * dh + dd;\n\
            if (tl < nt) {\n\
                const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh + dd;\n\
                const float4 k4 = *((device const float4 *)(kc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);\n\
            } else {\n\
                *((threadgroup half4 *)kdst) = half4(0.0h);\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* S = Q * K^T : 4 key-fragments of 8, accumulated over head-dim fragments. */\n\
        for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            for (uint dc = 0u; dc < ndh; dc++) {\n\
                simdgroup_half8x8 qf, kf8;\n\
                simdgroup_load(qf, qsh + (sg * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_load(kf8, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, true);\n\
                simdgroup_multiply_accumulate(acc_s, qf, kf8, acc_s);\n\
            }\n\
            simdgroup_store(acc_s, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* Online softmax over this key block, across ALL 32 lanes: 4 lanes per query row,\n\
           8 keys each, combined with simd shuffles. The first version ran this on 8 lanes\n\
           (one per row) with 24 idle while each walked all 32 keys serially — the matrix ops\n\
           around it are fast, so that scalar phase was the limiter. */\n\
        {\n\
            const uint r    = e >> 2;          /* query row 0..7   */\n\
            const uint part = e & 3u;          /* key quarter 0..3 */\n\
            const uint c0   = part * (KB / 4u);\n\
            const uint gq   = q0 + r;\n\
            const uint seq  = pos + gq + 1u;\n\
            threadgroup float *srow = ssh + sg * 8u * KB + r * KB;\n\
            const float m_old = mst[sg * 8u + r];\n\
            float mpart = m_old;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const bool ok = (gq < kq) && (c < nt) && (t0 + c < seq);\n\
                const float v = ok ? srow[c] * scale : -INFINITY;\n\
                srow[c] = v;\n\
                mpart = max(mpart, v);\n\
            }\n\
            /* reduce max across the 4 lanes owning this row (lanes r*4 .. r*4+3) */\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 1u));\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 2u));\n\
            const float m_new = mpart;\n\
            float lpart = 0.0f;\n\
            threadgroup float *prow = ssh + sg * 8u * KB + r * KB;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const float sv = srow[c];\n\
                const float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);\n\
                prow[c] = pv;\n\
                lpart += pv;\n\
            }\n\
            lpart += simd_shuffle_xor(lpart, 1u);\n\
            lpart += simd_shuffle_xor(lpart, 2u);\n\
            const float corr = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);\n\
            if (part == 0u) {\n\
                mst[sg * 8u + r] = m_new;\n\
                lst[sg * 8u + r] = lst[sg * 8u + r] * corr + lpart;\n\
                for (uint c = 0u; c < 8u; c++)\n\
                    dsh[sg * 64u + r * 8u + c] = (half)((c == r) ? corr : 0.0f);\n\
            }\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* O = diag(corr) * O  — per-row rescale as ONE matrix multiply per fragment. */\n\
        simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }\n\
        /* O += P * V */\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
                /* FLOAT fragments: P is already float, V comes STRAIGHT FROM THE f32 RING\n\
                   (stride kv_row) — no vsh, no half conversion, 8 KB of threadgroup memory\n\
                   freed for a larger key block. */\n\
                simdgroup_float8x8 pf, vf;\n\
                simdgroup_load(pf, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
                const ulong vbase = (ulong)(t0 + kf * 8u) * kv_row + (ulong)kvh * dh + dc * 8u;\n\
                simdgroup_load(vf, vc + vbase, kv_row, 0, false);\n\
                simdgroup_multiply_accumulate(acc_o[dc], pf, vf, acc_o[dc]);\n\
            }\n\
        }\n\
    }\n\
    /* Normalize by the running sum, again as a diagonal multiply. */\n\
    if (e < 8u) {\n\
        const float l = lst[sg * 8u + e];\n\
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
        for (uint c = 0u; c < 8u; c++) dsh[sg * 64u + e * 8u + c] = (half)((c == e) ? inv : 0.0f);\n\
    }\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 dinv;\n\
    simdgroup_load(dinv, dsh + sg * 64u, 8, 0, false);\n\
    for (uint dc = 0u; dc < ndh; dc++) {\n\
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
        simdgroup_multiply_accumulate(tmp, dinv, acc_o[dc], tmp);\n\
        if (q0 < kq)\n\
            simdgroup_store(tmp, out + (ulong)(q0 * nh + head) * dh + dc * 8u, (ulong)nh * dh, 0, false);\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmav compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_mmav", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmav lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mmav pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mmav_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mmav_pipeline.get().unwrap())
    }

    /// Q-blocked, K/V-tiled causal flash attention for PREFILL — the remaining prefill lever.
    ///
    /// The per-query kernels (tree and simd_sum alike) are BANDWIDTH-bound, not barrier-bound:
    /// every (query, head) threadgroup streams the entire K/V ring, so a 256-row chunk at 32
    /// heads moves ~10.7 GB per layer, ≈13 ms at ~800 GB/s — which is what they measured.
    /// Switching the dot product to simd_sum only bought 1.2×. Here BQ=8 queries of one head
    /// share a staged K/V tile, cutting that traffic 8×.
    ///
    /// Threadgroup = 8 simdgroups (256 threads); simdgroup `sg` owns query `qblock*8+sg`,
    /// lane `e` owns head-dim elements `e, e+32, ...`. Keys are staged BK=16 at a time, so
    /// the two barriers per tile amortize over 16 keys instead of costing 8 per key.
    /// Causality is per-query (`seq = pos + qi + 1`), so queries in a block mask independently.
    /// Requires dh % 32 == 0 and dh <= 256.
    /// simdgroup-MATRIX causal flash attention for PREFILL — QK^T and PV as 8×8 fragments.
    ///
    /// Q-blocking (the tiled kernel) removed the K/V bandwidth problem, leaving attention
    /// compute-bound at ~376 GFLOP/s on a scalar per-key inner loop — roughly 20× below what
    /// the same hardware does in our GEMMs. This applies the GEMM lesson to attention: the
    /// per-key `simd_sum` dot becomes `simdgroup_multiply_accumulate` over 8×8 tiles.
    ///
    /// Layout: threadgroup = 4 simdgroups (128 threads), ONE head, 32 queries (simdgroup `sg`
    /// owns queries `qblk*32 + sg*8 .. +8`). Keys are staged KB=32 at a time as half.
    /// S = Q·Kᵀ needs K transposed, which `simdgroup_load(..., transpose=true)` provides
    /// directly from the [key][dh] staging, so no separate transpose pass is needed.
    ///
    /// The online softmax rescale is the awkward part: O must be scaled by a PER-ROW
    /// correction each key block, which simdgroup matrices cannot do elementwise. Doing it
    /// as `O = diag(corr) · O` costs one simdgroup multiply per fragment instead of a
    /// store/scale/reload round trip through threadgroup memory.
    ///
    /// Requires dh % 8 == 0 and dh <= 128. Shared: q/k/v 8 KB each + S/P/stats ≈ 27 KB.
    pub(crate) fn ensure_qwen_attn_verify_mma_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_mma_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define QB 32u\n\
#define KB 32u\n\
kernel void ds4_kernel_qwen_attn_verify_mma(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qblk = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint q0   = qblk * QB + sg * 8u;   /* first query of this simdgroup */\n\
    const uint ndh  = dh / 8u;               /* head-dim fragments */\n\
    threadgroup half  qsh[QB * 128];\n\
    threadgroup half  ksh[KB * 128];\n\
    threadgroup half  vsh[KB * 128];\n\
    threadgroup float ssh[4 * 8 * KB];       /* S / P scratch, per simdgroup */\n\
    threadgroup half  psh[4 * 8 * KB];\n\
    threadgroup float mst[4 * 8];            /* running max per query */\n\
    threadgroup float lst[4 * 8];            /* running sum per query */\n\
    threadgroup half  dsh[4 * 64];           /* per-simdgroup diagonal matrix */\n\
    /* Stage Q for the whole threadgroup once. */\n\
    for (uint idx = tpitg; idx < QB * dh; idx += 128u) {\n\
        const uint qq = idx / dh;\n\
        const uint dd = idx % dh;\n\
        const uint gq = qblk * QB + qq;\n\
        qsh[qq * dh + dd] = (gq < kq) ? (half)q[(ulong)(gq * nh + head) * dh + dd] : (half)0;\n\
    }\n\
    if (e < 8u) { mst[sg * 8u + e] = -INFINITY; lst[sg * 8u + e] = 0.0f; }\n\
    simdgroup_float8x8 acc_o[16];\n\
    for (uint i = 0u; i < ndh; i++) acc_o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
    const uint qlast   = min(qblk * QB + QB - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += KB) {\n\
        const uint nt = min(KB, seq_max - t0);\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* VECTORIZED staging: one float4 load + one half4 store per 4 elements instead of\n\
           four scalar load/convert/store triples. Same addresses, same coalescing (adjacent\n\
           threads still take adjacent 16-byte chunks) — only the instruction count changes.\n\
           K/V staging is ~16% of attention BANDWIDTH but ~192 scalar ops per thread per key\n\
           block against ~144 matrix instructions, so it may be INSTRUCTION-bound. */\n\
        for (uint i4 = tpitg; i4 < (KB * dh) / 4u; i4 += 128u) {\n\
            const uint e0 = i4 * 4u;\n\
            const uint tl = e0 / dh;\n\
            const uint dd = e0 % dh;\n\
            threadgroup half *kdst = ksh + tl * dh + dd;\n\
            threadgroup half *vdst = vsh + tl * dh + dd;\n\
            if (tl < nt) {\n\
                const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh + dd;\n\
                const float4 k4 = *((device const float4 *)(kc + base));\n\
                const float4 v4 = *((device const float4 *)(vc + base));\n\
                *((threadgroup half4 *)kdst) = half4((half)k4.x, (half)k4.y, (half)k4.z, (half)k4.w);\n\
                *((threadgroup half4 *)vdst) = half4((half)v4.x, (half)v4.y, (half)v4.z, (half)v4.w);\n\
            } else {\n\
                *((threadgroup half4 *)kdst) = half4(0.0h);\n\
                *((threadgroup half4 *)vdst) = half4(0.0h);\n\
            }\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* S = Q * K^T : 4 key-fragments of 8, accumulated over head-dim fragments. */\n\
        for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            for (uint dc = 0u; dc < ndh; dc++) {\n\
                simdgroup_half8x8 qf, kf8;\n\
                simdgroup_load(qf, qsh + (sg * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_load(kf8, ksh + (kf * 8u) * dh + dc * 8u, dh, 0, true);\n\
                simdgroup_multiply_accumulate(acc_s, qf, kf8, acc_s);\n\
            }\n\
            simdgroup_store(acc_s, ssh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* Online softmax over this key block, across ALL 32 lanes: 4 lanes per query row,\n\
           8 keys each, combined with simd shuffles. The first version ran this on 8 lanes\n\
           (one per row) with 24 idle while each walked all 32 keys serially — the matrix ops\n\
           around it are fast, so that scalar phase was the limiter. */\n\
        {\n\
            const uint r    = e >> 2;          /* query row 0..7   */\n\
            const uint part = e & 3u;          /* key quarter 0..3 */\n\
            const uint c0   = part * (KB / 4u);\n\
            const uint gq   = q0 + r;\n\
            const uint seq  = pos + gq + 1u;\n\
            threadgroup float *srow = ssh + sg * 8u * KB + r * KB;\n\
            const float m_old = mst[sg * 8u + r];\n\
            float mpart = m_old;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const bool ok = (gq < kq) && (c < nt) && (t0 + c < seq);\n\
                const float v = ok ? srow[c] * scale : -INFINITY;\n\
                srow[c] = v;\n\
                mpart = max(mpart, v);\n\
            }\n\
            /* reduce max across the 4 lanes owning this row (lanes r*4 .. r*4+3) */\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 1u));\n\
            mpart = max(mpart, simd_shuffle_xor(mpart, 2u));\n\
            const float m_new = mpart;\n\
            float lpart = 0.0f;\n\
            threadgroup half *prow = psh + sg * 8u * KB + r * KB;\n\
            for (uint c = c0; c < c0 + KB / 4u; c++) {\n\
                const float sv = srow[c];\n\
                const float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);\n\
                prow[c] = (half)pv;\n\
                lpart += pv;\n\
            }\n\
            lpart += simd_shuffle_xor(lpart, 1u);\n\
            lpart += simd_shuffle_xor(lpart, 2u);\n\
            const float corr = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);\n\
            if (part == 0u) {\n\
                mst[sg * 8u + r] = m_new;\n\
                lst[sg * 8u + r] = lst[sg * 8u + r] * corr + lpart;\n\
                for (uint c = 0u; c < 8u; c++)\n\
                    dsh[sg * 64u + r * 8u + c] = (half)((c == r) ? corr : 0.0f);\n\
            }\n\
        }\n\
        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
        /* O = diag(corr) * O  — per-row rescale as ONE matrix multiply per fragment. */\n\
        simdgroup_half8x8 dmat;\n\
        simdgroup_load(dmat, dsh + sg * 64u, 8, 0, false);\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
            simdgroup_multiply_accumulate(tmp, dmat, acc_o[dc], tmp);\n\
            acc_o[dc] = tmp;\n\
        }\n\
        /* O += P * V */\n\
        for (uint dc = 0u; dc < ndh; dc++) {\n\
            for (uint kf = 0u; kf < KB / 8u; kf++) {\n\
                simdgroup_half8x8 pf, vf;\n\
                simdgroup_load(pf, psh + sg * 8u * KB + kf * 8u, KB, 0, false);\n\
                simdgroup_load(vf, vsh + (kf * 8u) * dh + dc * 8u, dh, 0, false);\n\
                simdgroup_multiply_accumulate(acc_o[dc], pf, vf, acc_o[dc]);\n\
            }\n\
        }\n\
    }\n\
    /* Normalize by the running sum, again as a diagonal multiply. */\n\
    if (e < 8u) {\n\
        const float l = lst[sg * 8u + e];\n\
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
        for (uint c = 0u; c < 8u; c++) dsh[sg * 64u + e * 8u + c] = (half)((c == e) ? inv : 0.0f);\n\
    }\n\
    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
    simdgroup_half8x8 dinv;\n\
    simdgroup_load(dinv, dsh + sg * 64u, 8, 0, false);\n\
    for (uint dc = 0u; dc < ndh; dc++) {\n\
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
        simdgroup_multiply_accumulate(tmp, dinv, acc_o[dc], tmp);\n\
        if (q0 < kq)\n\
            simdgroup_store(tmp, out + (ulong)(q0 * nh + head) * dh + dc * 8u, (ulong)nh * dh, 0, false);\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mma compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_mma", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mma lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_mma pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_mma_pipeline.set(pso);
        Ok(self.qwen_attn_verify_mma_pipeline.get().unwrap())
    }

    /// Q-blocked, K/V-tiled causal flash attention for PREFILL — the remaining prefill lever.
    ///
    /// The per-query kernels (tree and simd_sum alike) are BANDWIDTH-bound, not barrier-bound:
    /// every (query, head) threadgroup streams the entire K/V ring, so a 256-row chunk at 32
    /// heads moves ~10.7 GB per layer, ≈13 ms at ~800 GB/s — which is what they measured.
    /// Switching the dot product to simd_sum only bought 1.2×. Here BQ=8 queries of one head
    /// share a staged K/V tile, cutting that traffic 8×.
    ///
    /// Threadgroup = 8 simdgroups (256 threads); simdgroup `sg` owns query `qblock*8+sg`,
    /// lane `e` owns head-dim elements `e, e+32, ...`. Keys are staged BK=16 at a time, so
    /// the two barriers per tile amortize over 16 keys instead of costing 8 per key.
    /// Causality is per-query (`seq = pos + qi + 1`), so queries in a block mask independently.
    /// Requires dh % 32 == 0 and dh <= 256.
    pub(crate) fn ensure_qwen_attn_verify_tiled_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_tiled_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
#define BQ 8u\n\
#define BK 16u\n\
kernel void ds4_kernel_qwen_attn_verify_tiled(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        constant uint      &kq     [[buffer(10)]],\n\
        uint   tgid  [[threadgroup_position_in_grid]],\n\
        uint   tpitg [[thread_index_in_threadgroup]],\n\
        uint   sg    [[simdgroup_index_in_threadgroup]],\n\
        uint   e     [[thread_index_in_simdgroup]]) {\n\
    const uint head   = tgid % nh;\n\
    const uint qblock = tgid / nh;\n\
    const uint kvh    = head / group;\n\
    const uint qi     = qblock * BQ + sg;\n\
    const bool active = qi < kq;\n\
    const uint seq    = pos + qi + 1u;\n\
    /* Keys needed by ANY query in this block (the last one needs the most). */\n\
    const uint qlast   = min(qblock * BQ + BQ - 1u, kq - 1u);\n\
    const uint seq_max = pos + qlast + 1u;\n\
    threadgroup float ksh[BK * 256];\n\
    threadgroup float vsh[BK * 256];\n\
    const ulong qbase = (ulong)(qi * nh + head) * dh;\n\
    float qreg[8];\n\
    float acc[8];\n\
    uint nj = 0u;\n\
    for (uint j = 0u; e + j*32u < dh; j++) {\n\
        qreg[j] = active ? q[qbase + e + j*32u] : 0.0f;\n\
        acc[j] = 0.0f;\n\
        nj++;\n\
    }\n\
    float m = -INFINITY;\n\
    float l = 0.0f;\n\
    for (uint t0 = 0u; t0 < seq_max; t0 += BK) {\n\
        const uint nt = min(BK, seq_max - t0);\n\
        /* Stage nt keys/values cooperatively: all 256 threads, then reused by 8 queries. */\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint idx = tpitg; idx < nt * dh; idx += BQ * 32u) {\n\
            const uint tl = idx / dh;\n\
            const uint el = idx % dh;\n\
            const ulong base = (ulong)(t0 + tl) * kv_row + (ulong)kvh * dh;\n\
            ksh[tl * dh + el] = kc[base + el];\n\
            vsh[tl * dh + el] = vc[base + el];\n\
        }\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        if (!active) continue;\n\
        for (uint tl = 0u; tl < nt; tl++) {\n\
            if (t0 + tl >= seq) break;  /* causal mask, per query */\n\
            float partial = 0.0f;\n\
            for (uint j = 0u; j < nj; j++) partial += qreg[j] * ksh[tl * dh + e + j*32u];\n\
            const float s = simd_sum(partial) * scale;\n\
            const float m_new = max(m, s);\n\
            const float corr = exp(m - m_new);\n\
            const float p = exp(s - m_new);\n\
            l = l * corr + p;\n\
            for (uint j = 0u; j < nj; j++) acc[j] = acc[j] * corr + p * vsh[tl * dh + e + j*32u];\n\
            m = m_new;\n\
        }\n\
    }\n\
    if (!active) return;\n\
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
    for (uint j = 0u; j < nj; j++) out[qbase + e + j*32u] = acc[j] * inv;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_tiled compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_tiled", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_tiled lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_tiled pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_tiled_pipeline.set(pso);
        Ok(self.qwen_attn_verify_tiled_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_qwen_attn_verify_flash_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_flash_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_attn_verify_flash(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        uint   tgid [[threadgroup_position_in_grid]],\n\
        uint   e    [[thread_position_in_threadgroup]]) {\n\
    const uint head = tgid % nh;\n\
    const uint qi   = tgid / nh;\n\
    const uint kvh  = head / group;\n\
    const uint seq  = pos + qi + 1u;\n\
    const ulong qbase = (ulong)(qi * nh + head) * dh;\n\
    float qreg[8];\n\
    float acc[8];\n\
    uint nj = 0u;\n\
    for (uint j = 0u; e + j*32u < dh; j++) { qreg[j] = q[qbase + e + j*32u]; acc[j] = 0.0f; nj++; }\n\
    float m = -INFINITY;\n\
    float l = 0.0f;\n\
    for (uint t = 0u; t < seq; t++) {\n\
        const ulong base = (ulong)t * kv_row + (ulong)kvh * dh;\n\
        float partial = 0.0f;\n\
        for (uint j = 0u; j < nj; j++) partial += qreg[j] * kc[base + e + j*32u];\n\
        const float s = simd_sum(partial) * scale;\n\
        const float m_new = max(m, s);\n\
        const float corr = exp(m - m_new);\n\
        const float p = exp(s - m_new);\n\
        l = l * corr + p;\n\
        for (uint j = 0u; j < nj; j++) acc[j] = acc[j] * corr + p * vc[base + e + j*32u];\n\
        m = m_new;\n\
    }\n\
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n\
    for (uint j = 0u; j < nj; j++) out[qbase + e + j*32u] = acc[j] * inv;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_flash compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify_flash", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_flash lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify_flash pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_flash_pipeline.set(pso);
        Ok(self.qwen_attn_verify_flash_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_qwen_attn_verify_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.qwen_attn_verify_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_qwen_attn_verify(\n\
        device const float *q      [[buffer(0)]],\n\
        device const float *kc     [[buffer(1)]],\n\
        device const float *vc     [[buffer(2)]],\n\
        device float       *out    [[buffer(3)]],\n\
        constant uint      &dh     [[buffer(4)]],\n\
        constant uint      &kv_row [[buffer(5)]],\n\
        constant uint      &group  [[buffer(6)]],\n\
        constant uint      &pos    [[buffer(7)]],\n\
        constant uint      &nh     [[buffer(8)]],\n\
        constant float     &scale  [[buffer(9)]],\n\
        uint   tgid [[threadgroup_position_in_grid]],\n\
        uint   e    [[thread_position_in_threadgroup]],\n\
        uint   tcnt [[threads_per_threadgroup]]) {\n\
    uint head = tgid % nh;\n\
    uint qi = tgid / nh;\n\
    uint kvh = head / group;\n\
    uint seq = pos + qi + 1u;\n\
    float qe = q[(qi * nh + head) * dh + e];\n\
    threadgroup float red[256];\n\
    threadgroup float s_sh;\n\
    float acc = 0.0f;\n\
    float m = -INFINITY;\n\
    float l = 0.0f;\n\
    for (uint t = 0u; t < seq; t++) {\n\
        ulong base = (ulong)t * kv_row + (ulong)kvh * dh;\n\
        red[e] = qe * kc[base + e];\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        for (uint s = tcnt / 2u; s > 0u; s >>= 1u) {\n\
            if (e < s) red[e] += red[e + s];\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        }\n\
        if (e == 0u) s_sh = red[0] * scale;\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
        float sv = s_sh;\n\
        float mn = max(m, sv);\n\
        float corr = exp(m - mn);\n\
        float p = exp(sv - mn);\n\
        l = l * corr + p;\n\
        acc = acc * corr + p * vc[base + e];\n\
        m = mn;\n\
        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    }\n\
    out[(qi * nh + head) * dh + e] = (l > 0.0f) ? (acc / l) : 0.0f;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_qwen_attn_verify", None)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("qwen_attn_verify pipeline failed: {}", e))?;
        let _ = self.qwen_attn_verify_pipeline.set(pso);
        Ok(self.qwen_attn_verify_pipeline.get().unwrap())
    }

    /// Plain f32 RMSNorm on Metal over a single row of `x.len()` floats.
    /// Matches `glm5_ref::rms_norm` (rows==1).
    pub(crate) fn glm_rms_norm_impl(&self, x: &[f32], gamma: &[f32], eps: f32) -> Result<Vec<f32>> {
        let dim = x.len();
        anyhow::ensure!(
            gamma.len() == dim,
            "glm_rms_norm: x.len ({dim}) != gamma.len ({})",
            gamma.len()
        );
        anyhow::ensure!(dim > 0, "glm_rms_norm: empty");
        let pipeline = self.ensure_glm_rms_norm_pipeline()?.to_owned();
        let x_buf = new_input_buffer(&self.device, x);
        let g_buf = new_input_buffer(&self.device, gamma);
        let out_buf = new_output_buffer::<f32>(&self.device, dim);

        let mut tcnt: u64 = 1;
        while tcnt < 256 && tcnt < dim as u64 {
            tcnt <<= 1;
        }
        let tcnt = tcnt.min(256).max(1);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &x_buf, 0);
        crate::macos::cc_sb(enc, 1, &g_buf, 0);
        crate::macos::cc_sb(enc, 2, &out_buf, 0);
        let dd = dim as u32;
        enc.set_bytes(3, 4, &dd as *const _ as *const _);
        enc.set_bytes(4, 4, &eps as *const _ as *const _);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(1, 1, 1),
            metal::MTLSize::new(tcnt, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_rms_norm_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, dim) })
    }

    // ───────────────────────── interleaved RoPE ─────────────────────────

    /// Build (or fetch cached) the GLM interleaved-RoPE pipeline.
    ///
    /// One thread per `(row, pair)`: `pair` in `[0, rope_dim/2)`. For row `r`
    /// at position `pos[r]`, rotates `(v[2i], v[2i+1])`:
    /// ```text
    ///   freq = theta^(-2i / rope_dim)
    ///   a' = a*cos(pos*freq) - b*sin(pos*freq)
    ///   b' = a*sin(pos*freq) + b*cos(pos*freq)
    /// ```
    /// Each row is `vec_dim` long; only the first `rope_dim` lanes are rotated
    /// (the rest are copied through — covers the case where a head vector is
    /// longer than the rope span, though in GLM `rope_dim == vec_dim` for the
    /// pe split). Matches `glm5_ref::rope_apply(RopeConvention::Interleaved)`
    /// element-for-element (f32, same `theta^(-2i/dim)` and `sin_cos`).
    pub(crate) fn ensure_glm_rope_interleaved_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_rope_interleaved_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_rope_interleaved(\n\
        device const float *src      [[buffer(0)]],\n\
        device const int   *positions[[buffer(1)]],\n\
        device float       *dst      [[buffer(2)]],\n\
        constant uint      &vec_dim  [[buffer(3)]],\n\
        constant uint      &rope_dim [[buffer(4)]],\n\
        constant float     &theta    [[buffer(5)]],\n\
        uint2 gid [[thread_position_in_grid]]) {\n\
    uint row  = gid.y;\n\
    uint pair = gid.x;\n\
    uint half_dim = rope_dim / 2u;\n\
    if (pair >= half_dim) return;\n\
    uint base = row * vec_dim;\n\
    // copy-through any non-rope tail once, by the pair==0 thread.\n\
    if (pair == 0u) {\n\
        for (uint d = rope_dim; d < vec_dim; ++d) dst[base + d] = src[base + d];\n\
    }\n\
    float pos = (float)positions[row];\n\
    // theta^(-2i/rope_dim) computed in f64-ish via pow(float) to match the\n\
    // CPU oracle's (base^(-2i/dim)) double; float pow is close enough that the\n\
    // parity gate (1e-5) holds for the tested dims.\n\
    float exponent = -2.0f * (float)pair / (float)rope_dim;\n\
    float freq = pow(theta, exponent);\n\
    float ang = pos * freq;\n\
    float s = sin(ang);\n\
    float c = cos(ang);\n\
    uint i0 = base + 2u * pair;\n\
    float a = src[i0];\n\
    float b = src[i0 + 1u];\n\
    dst[i0]      = a * c - b * s;\n\
    dst[i0 + 1u] = a * s + b * c;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_rope_interleaved library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_rope_interleaved", None)
            .map_err(|e| anyhow::anyhow!("glm_rope_interleaved function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_rope_interleaved pipeline build failed: {}", e))?;
        let _ = self.glm_rope_interleaved_pipeline.set(pso);
        Ok(self.glm_rope_interleaved_pipeline.get().unwrap())
    }

    /// Apply interleaved RoPE on the GPU to `n_rows` rows of `vec_dim` floats
    /// each (`x.len() == n_rows * vec_dim`), rotating the first `rope_dim` lanes
    /// of each row at position `positions[r]`, theta `theta`. Returns the
    /// rotated buffer.
    pub(crate) fn glm_rope_interleaved_impl(
        &self,
        x: &[f32],
        positions: &[i32],
        vec_dim: usize,
        rope_dim: usize,
        theta: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(vec_dim > 0, "glm_rope: vec_dim must be > 0");
        anyhow::ensure!(rope_dim % 2 == 0, "glm_rope: rope_dim must be even");
        anyhow::ensure!(
            rope_dim <= vec_dim,
            "glm_rope: rope_dim ({rope_dim}) > vec_dim ({vec_dim})"
        );
        anyhow::ensure!(
            x.len() % vec_dim == 0,
            "glm_rope: x.len ({}) not a multiple of vec_dim ({vec_dim})",
            x.len()
        );
        let n_rows = x.len() / vec_dim;
        anyhow::ensure!(
            positions.len() == n_rows,
            "glm_rope: positions.len ({}) != n_rows ({n_rows})",
            positions.len()
        );

        let pipeline = self.ensure_glm_rope_interleaved_pipeline()?.to_owned();
        let x_buf = new_input_buffer(&self.device, x);
        let pos_buf = new_input_buffer(&self.device, positions);
        let dst_buf = new_output_buffer::<f32>(&self.device, x.len());

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &x_buf, 0);
        crate::macos::cc_sb(enc, 1, &pos_buf, 0);
        crate::macos::cc_sb(enc, 2, &dst_buf, 0);
        let vd = vec_dim as u32;
        let rd = rope_dim as u32;
        enc.set_bytes(3, 4, &vd as *const _ as *const _);
        enc.set_bytes(4, 4, &rd as *const _ as *const _);
        enc.set_bytes(5, 4, &theta as *const _ as *const _);
        let half = (rope_dim / 2).max(1) as u64;
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new(half, n_rows as u64, 1),
            metal::MTLSize::new(half.min(256), 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_rope_interleaved_impl");
        Ok(unsafe { read_buffer::<f32>(&dst_buf, x.len()) })
    }

    // ──────────────────────── sigmoid router scoring ────────────────────

    /// Build (or fetch cached) the GLM sigmoid-router pipeline. One thread per
    /// expert: `orig[e] = sigmoid(logits[e])`, `biased[e] = orig[e] + bias[e]`.
    pub(crate) fn ensure_glm_router_sigmoid_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_router_sigmoid_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_router_sigmoid(\n\
        device const float *logits [[buffer(0)]],\n\
        device const float *bias   [[buffer(1)]],\n\
        device float       *orig   [[buffer(2)]],\n\
        device float       *biased [[buffer(3)]],\n\
        constant uint      &n      [[buffer(4)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= n) return;\n\
    float s = 1.0f / (1.0f + exp(-logits[gid]));\n\
    orig[gid]   = s;\n\
    biased[gid] = s + bias[gid];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_router_sigmoid library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_router_sigmoid", None)
            .map_err(|e| anyhow::anyhow!("glm_router_sigmoid function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_router_sigmoid pipeline build failed: {}", e))?;
        let _ = self.glm_router_sigmoid_pipeline.set(pso);
        Ok(self.glm_router_sigmoid_pipeline.get().unwrap())
    }

    /// Compute `(orig, biased)` router scores on the GPU:
    /// `orig[e] = sigmoid(logits[e])`, `biased[e] = orig[e] + bias[e]`.
    /// Matches the first two lines of `glm5_ref::group_expert_select`.
    pub(crate) fn glm_router_sigmoid_impl(
        &self,
        logits: &[f32],
        bias: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = logits.len();
        anyhow::ensure!(
            bias.len() == n,
            "glm_router_sigmoid: bias.len ({}) != logits.len ({n})",
            bias.len()
        );
        let pipeline = self.ensure_glm_router_sigmoid_pipeline()?.to_owned();
        let lg_buf = new_input_buffer(&self.device, logits);
        let b_buf = new_input_buffer(&self.device, bias);
        let orig_buf = new_output_buffer::<f32>(&self.device, n);
        let biased_buf = new_output_buffer::<f32>(&self.device, n);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &lg_buf, 0);
        crate::macos::cc_sb(enc, 1, &b_buf, 0);
        crate::macos::cc_sb(enc, 2, &orig_buf, 0);
        crate::macos::cc_sb(enc, 3, &biased_buf, 0);
        let nn = n as u32;
        enc.set_bytes(4, 4, &nn as *const _ as *const _);
        let tg = (n as u64).min(256).max(1);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((n as u64).div_ceil(tg), 1, 1),
            metal::MTLSize::new(tg, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_router_sigmoid_impl");
        let orig = unsafe { read_buffer::<f32>(&orig_buf, n) };
        let biased = unsafe { read_buffer::<f32>(&biased_buf, n) };
        Ok((orig, biased))
    }

    // ─────────────────────── MLA attention (B1) ─────────────────────────
    //
    // The GLM-5.2 / DeepSeek-V3.2 MLA attention is NOT a generic flash kernel:
    // it scores over the FULL KV with TWO additive terms and an absorbed K/V
    // layout. Per (head h, query s), over each KV position t allowed by the
    // sparse mask (causal ∧ t∈top-k[s]):
    //
    //   logits[t] = scale*(q_nope[s,h]·k_abs[h,t])  +  scale*(q_pe[s,h]·k_pe[t])
    //   p = softmax_t(logits)             (mask → −inf → 0)
    //   out[s,h,:] = Σ_t p[t] * v_abs[h,t,:]
    //
    // where `scale = q_head_dim^-0.5`, q_pe/k_pe are already roped, and
    // (k_abs,v_abs) are the absorbed projections kv_latent@embed_q / @unembed_out
    // (computed on Metal via glm_matvec_f32 — this kernel takes them as inputs).
    // k_pe is shared across heads (MQA-style); q_pe/q_nope are per head.
    //
    // This fuses exactly the `glm5_ref::attention` softmax block. Self-contained
    // inline-MSL (no antirez V4 bridge): the V4 flash kernel is shaped for the
    // compressed ratio-4 ring; GLM is full-KV with this two-term absorbed score,
    // so a dedicated kernel is the faithful path.
    //
    // ONE thread per (s,h): it walks all t sequentially, so the softmax
    // reduction order is identical to the CPU oracle's sequential loop — i.e.
    // byte-faithful, not just within-tolerance. Correctness over raw occupancy
    // for this step (the production wide-KV variant can tile t later).

    /// Build (or fetch cached) the GLM MLA-attention pipeline.
    pub(crate) fn ensure_glm_mla_attn_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_attn_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_attn(\n\
        device const float *q_nope [[buffer(0)]],\n\
        device const float *q_pe   [[buffer(1)]],\n\
        device const float *k_abs  [[buffer(2)]],\n\
        device const float *v_abs  [[buffer(3)]],\n\
        device const float *k_pe   [[buffer(4)]],\n\
        device const uchar *mask   [[buffer(5)]],\n\
        device float       *out    [[buffer(6)]],\n\
        constant uint  &seq     [[buffer(7)]],\n\
        constant uint  &nh      [[buffer(8)]],\n\
        constant uint  &qk_nope [[buffer(9)]],\n\
        constant uint  &qk_rope [[buffer(10)]],\n\
        constant uint  &vhd     [[buffer(11)]],\n\
        constant float &scale   [[buffer(12)]],\n\
        constant uint  &k_stride[[buffer(13)]],\n\
        uint2 gid [[thread_position_in_grid]]) {\n\
    uint s = gid.y;\n\
    uint h = gid.x;\n\
    if (s >= seq || h >= nh) return;\n\
    device const float *qn = q_nope + ((ulong)(s*nh + h)) * qk_nope;\n\
    device const float *qp = q_pe   + ((ulong)(s*nh + h)) * qk_rope;\n\
    // pass 1: logits + running max over allowed t (sequential, oracle order)\n\
    float maxl = -INFINITY;\n\
    for (uint t = 0; t < seq; ++t) {\n\
        if (mask[(ulong)s*seq + t] == 0) continue;\n\
        device const float *ka = k_abs + ((ulong)(h*k_stride + t)) * qk_nope;\n\
        float dot = 0.0f;\n\
        for (uint d = 0; d < qk_nope; ++d) dot += qn[d] * ka[d];\n\
        device const float *kp = k_pe + (ulong)t * qk_rope;\n\
        float pdot = 0.0f;\n\
        for (uint d = 0; d < qk_rope; ++d) pdot += qp[d] * kp[d];\n\
        float lg = scale * dot + scale * pdot;\n\
        if (lg > maxl) maxl = lg;\n\
    }\n\
    // pass 2: exp-sum and weighted-V accumulate\n\
    device float *ob = out + ((ulong)(s*nh + h)) * vhd;\n\
    for (uint d = 0; d < vhd; ++d) ob[d] = 0.0f;\n\
    float denom = 0.0f;\n\
    for (uint t = 0; t < seq; ++t) {\n\
        if (mask[(ulong)s*seq + t] == 0) continue;\n\
        device const float *ka = k_abs + ((ulong)(h*k_stride + t)) * qk_nope;\n\
        float dot = 0.0f;\n\
        for (uint d = 0; d < qk_nope; ++d) dot += qn[d] * ka[d];\n\
        device const float *kp = k_pe + (ulong)t * qk_rope;\n\
        float pdot = 0.0f;\n\
        for (uint d = 0; d < qk_rope; ++d) pdot += qp[d] * kp[d];\n\
        float p = exp((scale * dot + scale * pdot) - maxl);\n\
        denom += p;\n\
        device const float *va = v_abs + ((ulong)(h*k_stride + t)) * vhd;\n\
        for (uint d = 0; d < vhd; ++d) ob[d] += p * va[d];\n\
    }\n\
    float inv = denom > 0.0f ? 1.0f / denom : 0.0f;\n\
    for (uint d = 0; d < vhd; ++d) ob[d] *= inv;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_mla_attn", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn pipeline build failed: {}", e))?;
        let _ = self.glm_mla_attn_pipeline.set(pso);
        Ok(self.glm_mla_attn_pipeline.get().unwrap())
    }

    /// Gather lever — single-query-row MLA. One thread per head attends the new
    /// query (q_nope[nh·qk_nope], q_pe[nh·qk_rope]) over ALL `seq` columns with no
    /// mask (every column allowed by construction: either the full <2048 cache or
    /// the gathered ascending top-k). The two-pass max/exp-sum/weighted-V math is
    /// byte-for-byte the square kernel's last-row path → bit-identical, but it
    /// drops the n_kv-1 dead query rows (O(n_kv²) branch term) and the mask buffer.
    /// SPLIT-K ROW MLA DECODE, pass 1. Same two stacked defects as the latent path: the serial
    /// kernel ran ONE THREAD per head (nh threads total, each wasting 31/32 of a SIMD unit) and
    /// walked every KV position -- twice, since it does a max pass then an accumulate pass with
    /// a 2048-entry logit cache to avoid recomputing QK.
    ///
    /// Here: grid (nh, nsplit), a full 32-lane simdgroup per threadgroup, lanes striding the
    /// qk_nope/qk_rope dots (combined with simd_sum) and owning a vhd/32 slice of the output
    /// accumulator. Uses ONLINE softmax, so it is single-pass and the 2048 cache limit -- above
    /// which the old kernel recomputed QK from scratch for every position -- disappears.
    ///
    /// ⚠ NOT bit-identical: dots reassociated, and two-pass softmax replaced by online softmax.
    pub(crate) fn ensure_glm_mla_row_splitk_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_row_splitk_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_row_splitk(\n\
        device const float *q_nope [[buffer(0)]],\n\
        device const float *q_pe   [[buffer(1)]],\n\
        device const float *k_abs  [[buffer(2)]],\n\
        device const float *v_abs  [[buffer(3)]],\n\
        device const float *k_pe   [[buffer(4)]],\n\
        device float       *pacc   [[buffer(5)]],\n\
        device float       *pm     [[buffer(6)]],\n\
        device float       *ps     [[buffer(7)]],\n\
        constant uint  &seq      [[buffer(8)]],\n\
        constant uint  &qk_nope  [[buffer(9)]],\n\
        constant uint  &qk_rope  [[buffer(10)]],\n\
        constant uint  &vhd      [[buffer(11)]],\n\
        constant float &scale    [[buffer(12)]],\n\
        constant uint  &k_stride [[buffer(13)]],\n\
        constant uint  &nsplit   [[buffer(14)]],\n\
        uint3 gid  [[threadgroup_position_in_grid]],\n\
        uint3 tpos [[thread_position_in_threadgroup]]) {\n\
    const uint h = gid.x;\n\
    const uint sp = gid.y;\n\
    const uint e = tpos.x;\n\
    const uint V = vhd / 32u;            /* output elements per lane, <=8 */\n\
    const uint chunk = (seq + nsplit - 1u) / nsplit;\n\
    const uint tbeg = sp * chunk;\n\
    const uint tend = min(tbeg + chunk, seq);\n\
    const uint po = h * nsplit + sp;\n\
    float acc[8];\n\
    for (uint i = 0; i < V; ++i) acc[i] = 0.0f;\n\
    if (tbeg >= tend) {\n\
        for (uint i = 0; i < V; ++i) pacc[(ulong)po * vhd + e * V + i] = 0.0f;\n\
        if (e == 0u) { pm[po] = -INFINITY; ps[po] = 0.0f; }\n\
        return;\n\
    }\n\
    device const float *qn = q_nope + (ulong)h * qk_nope;\n\
    device const float *qp = q_pe   + (ulong)h * qk_rope;\n\
    float M = -INFINITY;\n\
    float S = 0.0f;\n\
    for (uint t = tbeg; t < tend; ++t) {\n\
        device const float *ka = k_abs + ((ulong)(h * k_stride + t)) * qk_nope;\n\
        float dot = 0.0f;\n\
        for (uint d = e; d < qk_nope; d += 32u) dot += qn[d] * ka[d];\n\
        device const float *kp = k_pe + (ulong)t * qk_rope;\n\
        for (uint d = e; d < qk_rope; d += 32u) dot += qp[d] * kp[d];\n\
        const float lg = scale * simd_sum(dot);\n\
        const float m_new = max(M, lg);\n\
        const float corr = exp(M - m_new);\n\
        const float p = exp(lg - m_new);\n\
        S = S * corr + p;\n\
        device const float *va = v_abs + ((ulong)(h * k_stride + t)) * vhd;\n\
        for (uint i = 0; i < V; ++i) acc[i] = acc[i] * corr + p * va[e * V + i];\n\
        M = m_new;\n\
    }\n\
    for (uint i = 0; i < V; ++i) pacc[(ulong)po * vhd + e * V + i] = acc[i];\n\
    if (e == 0u) { pm[po] = M; ps[po] = S; }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_row_splitk compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_mla_row_splitk", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_row_splitk lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_mla_row_splitk pipeline failed: {}", e))?;
        let _ = self.glm_mla_row_splitk_pipeline.set(pso);
        Ok(self.glm_mla_row_splitk_pipeline.get().unwrap())
    }

    /// SPLIT-K ROW MLA DECODE, pass 2: merge partials straight into the output (v_abs is already
    /// the value, so unlike the latent path there is no projection to apply here).
    pub(crate) fn ensure_glm_mla_row_combine_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_row_combine_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_row_combine(\n\
        device const float *pacc [[buffer(0)]],\n\
        device const float *pm   [[buffer(1)]],\n\
        device const float *ps   [[buffer(2)]],\n\
        device float       *out  [[buffer(3)]],\n\
        constant uint &vhd    [[buffer(4)]],\n\
        constant uint &nsplit [[buffer(5)]],\n\
        uint3 gid  [[threadgroup_position_in_grid]],\n\
        uint3 tpos [[thread_position_in_threadgroup]]) {\n\
    const uint h = gid.x;\n\
    const uint e = tpos.x;\n\
    float M = -INFINITY;\n\
    for (uint s = 0; s < nsplit; ++s) M = max(M, pm[h * nsplit + s]);\n\
    if (M == -INFINITY) {\n\
        for (uint d = e; d < vhd; d += 32u) out[(ulong)h * vhd + d] = 0.0f;\n\
        return;\n\
    }\n\
    float S = 0.0f;\n\
    for (uint s = 0; s < nsplit; ++s) {\n\
        const float mi = pm[h * nsplit + s];\n\
        if (mi == -INFINITY) continue;\n\
        S += ps[h * nsplit + s] * exp(mi - M);\n\
    }\n\
    const float inv = (S > 0.0f) ? (1.0f / S) : 0.0f;\n\
    for (uint d = e; d < vhd; d += 32u) {\n\
        float a = 0.0f;\n\
        for (uint s = 0; s < nsplit; ++s) {\n\
            const float mi = pm[h * nsplit + s];\n\
            if (mi == -INFINITY) continue;\n\
            a += pacc[(ulong)(h * nsplit + s) * vhd + d] * exp(mi - M);\n\
        }\n\
        out[(ulong)h * vhd + d] = a * inv;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_row_combine compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_mla_row_combine", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_row_combine lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_mla_row_combine pipeline failed: {}", e))?;
        let _ = self.glm_mla_row_combine_pipeline.set(pso);
        Ok(self.glm_mla_row_combine_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_mla_attn_row_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_attn_row_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_attn_row(\n\
        device const float *q_nope [[buffer(0)]],\n\
        device const float *q_pe   [[buffer(1)]],\n\
        device const float *k_abs  [[buffer(2)]],\n\
        device const float *v_abs  [[buffer(3)]],\n\
        device const float *k_pe   [[buffer(4)]],\n\
        device float       *out    [[buffer(5)]],\n\
        constant uint  &seq     [[buffer(6)]],\n\
        constant uint  &nh      [[buffer(7)]],\n\
        constant uint  &qk_nope [[buffer(8)]],\n\
        constant uint  &qk_rope [[buffer(9)]],\n\
        constant uint  &vhd     [[buffer(10)]],\n\
        constant float &scale   [[buffer(11)]],\n\
        constant uint  &k_stride[[buffer(12)]],\n\
        uint h [[thread_position_in_grid]]) {\n\
    threadgroup float lg_cache[2048];  /* 1 tg/head → per-head logit cache (8KB) */\n\
    if (h >= nh) return;\n\
    device const float *qn = q_nope + (ulong)h * qk_nope;\n\
    device const float *qp = q_pe   + (ulong)h * qk_rope;\n\
    float maxl = -INFINITY;\n\
    for (uint t = 0; t < seq; ++t) {\n\
        device const float *ka = k_abs + ((ulong)(h*k_stride + t)) * qk_nope;\n\
        float dot = 0.0f;\n\
        for (uint d = 0; d < qk_nope; ++d) dot += qn[d] * ka[d];\n\
        device const float *kp = k_pe + (ulong)t * qk_rope;\n\
        float pdot = 0.0f;\n\
        for (uint d = 0; d < qk_rope; ++d) pdot += qp[d] * kp[d];\n\
        float lg = scale * dot + scale * pdot;\n\
        if (t < 2048u) lg_cache[t] = lg;  /* cache pass-1 logit; pass 2 reuses it */\n\
        if (lg > maxl) maxl = lg;\n\
    }\n\
    device float *ob = out + (ulong)h * vhd;\n\
    for (uint d = 0; d < vhd; ++d) ob[d] = 0.0f;\n\
    float denom = 0.0f;\n\
    for (uint t = 0; t < seq; ++t) {\n\
        float lg;\n\
        if (t < 2048u) {\n\
            lg = lg_cache[t];  /* skip k_abs/k_pe re-read + QK recompute */\n\
        } else {\n\
            device const float *ka = k_abs + ((ulong)(h*k_stride + t)) * qk_nope;\n\
            float dot = 0.0f;\n\
            for (uint d = 0; d < qk_nope; ++d) dot += qn[d] * ka[d];\n\
            device const float *kp = k_pe + (ulong)t * qk_rope;\n\
            float pdot = 0.0f;\n\
            for (uint d = 0; d < qk_rope; ++d) pdot += qp[d] * kp[d];\n\
            lg = scale * dot + scale * pdot;\n\
        }\n\
        float p = exp(lg - maxl);\n\
        denom += p;\n\
        device const float *va = v_abs + ((ulong)(h*k_stride + t)) * vhd;\n\
        for (uint d = 0; d < vhd; ++d) ob[d] += p * va[d];\n\
    }\n\
    float inv = denom > 0.0f ? 1.0f / denom : 0.0f;\n\
    for (uint d = 0; d < vhd; ++d) ob[d] *= inv;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn_row compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_mla_attn_row", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn_row lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn_row pipeline build failed: {}", e))?;
        let _ = self.glm_mla_attn_row_pipeline.set(pso);
        Ok(self.glm_mla_attn_row_pipeline.get().unwrap())
    }

    /// Latent-MLA step 1 (DS4_MLA_LATENT): absorb W_UK into Q.
    /// `qk_low[h,l] = Σ_{d<qk_nope} q_nope[h,d] · k_b[h,l,d]` — once per token, so the
    /// per-head k_abs ring is never materialized. k_b is the SAME Q8_0 GGUF tensor the
    /// absorb path reads: flat element (h,l,d) at h·kv_lora·qk_nope + l·qk_nope + d,
    /// i.e. each (h,l) output owns a contiguous qk_nope-long Q8_0 row (qk_nope/32 blocks
    /// of 34 bytes). Ported from antirez `kernel_glm_qk_lowrank_q8_0_glm52`. One thread
    /// per (h,l) output.
    pub(crate) fn ensure_glm_qk_lowrank_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_qk_lowrank_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_qk_lowrank(\n\
        device const float *q_nope [[buffer(0)]],\n\
        device const uchar *kb     [[buffer(1)]],\n\
        device float       *qk_low [[buffer(2)]],\n\
        constant uint &nh      [[buffer(3)]],\n\
        constant uint &kv_lora [[buffer(4)]],\n\
        constant uint &qk_nope [[buffer(5)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= nh * kv_lora) return;\n\
    uint l = gid % kv_lora;\n\
    uint h = gid / kv_lora;\n\
    device const float *qn = q_nope + (ulong)h * qk_nope;\n\
    uint nblk = qk_nope / 32u;  /* qk_nope is a multiple of 32 (192 → 6) */\n\
    device const uchar *row = kb + (ulong)(h * kv_lora + l) * (ulong)(nblk * 34u);\n\
    float acc = 0.0f;\n\
    for (uint b = 0; b < nblk; ++b) {\n\
        device const uchar *bp = row + (ulong)b * 34ul;\n\
        ushort hb = (ushort)bp[0] | ((ushort)bp[1] << 8);\n\
        float dq = (float)as_type<half>(hb);\n\
        uint base = b * 32u;\n\
        for (uint i = 0; i < 32u; ++i) {\n\
            int q = (int)(char)bp[2u + i];\n\
            acc += dq * (float)q * qn[base + i];\n\
        }\n\
    }\n\
    qk_low[(ulong)h * kv_lora + l] = acc;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_qk_lowrank compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_qk_lowrank", None)
            .map_err(|e| anyhow::anyhow!("glm_qk_lowrank lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_qk_lowrank pipeline build failed: {}", e))?;
        let _ = self.glm_qk_lowrank_pipeline.set(pso);
        Ok(self.glm_qk_lowrank_pipeline.get().unwrap())
    }

    /// Latent-MLA step 2 (DS4_MLA_LATENT): attend in latent space + apply W_UV.
    /// Per head (one thread/head, mirroring `ds4_kernel_glm_mla_attn_row`) but reading
    /// the HEAD-SHARED latent + k_pe instead of per-head k_abs/v_abs:
    ///   score[t] = scale · ( Σ_l qk_low[h,l]·latent[t,l] + Σ_r q_pe[h,r]·k_pe[t,r] )
    ///   lora[l]  = Σ_t softmax(score)_t · latent[t,l]              (online softmax)
    ///   out[h,d] = Σ_l lora[l] · v_b[h,d,l]                        (W_UV, Q8_0)
    /// q_pe and k_pe are ALREADY pre-roped (same as the row-MLA path) → plain dot, no
    /// in-kernel rope. v_b flat (h,d,l) at h·vhd·kv_lora + d·kv_lora + l: each (h,d) owns
    /// a contiguous kv_lora-long Q8_0 row. `lat_stride` selects contiguous (seq) vs a
    /// cap-strided ring. Ported from antirez `kernel_glm_attention_indexed_decode`.
    /// SPLIT-K LATENT MLA DECODE, pass 1. Fixes TWO stacked defects in the serial kernel:
    ///
    ///  1. it dispatched `MTLSize(nh,1,1)` threadgroups of `MTLSize(1,1,1)` -- ONE THREAD each,
    ///     so `nh` threads ran the whole attention AND each occupied a 32-wide SIMD unit with a
    ///     single active lane, wasting 31/32 of it;
    ///  2. each thread walked every KV position serially.
    ///
    /// Here the grid is (nh, nsplit) with a full 32-lane simdgroup per threadgroup: lane `e`
    /// owns the `kv_lora/32` slice of the latent accumulator, the QK dot products are lane
    /// partials combined with `simd_sum`, and the KV range is split across threadgroups. Each
    /// emits a partial (M, S, lora-slice); `..._combine` merges them and applies the V
    /// projection once.
    ///
    /// ⚠ NOT bit-identical: the dot products and the KV walk are both reassociated.
    pub(crate) fn ensure_glm_mla_latent_splitk_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_latent_splitk_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_latent_splitk(\n\
        device const float *qk_low [[buffer(0)]],\n\
        device const float *q_pe   [[buffer(1)]],\n\
        device const float *latent [[buffer(2)]],\n\
        device const float *k_pe   [[buffer(3)]],\n\
        device float       *plora  [[buffer(4)]],\n\
        device float       *pm     [[buffer(5)]],\n\
        device float       *ps     [[buffer(6)]],\n\
        constant uint  &seq     [[buffer(7)]],\n\
        constant uint  &kv_lora [[buffer(8)]],\n\
        constant uint  &qk_rope [[buffer(9)]],\n\
        constant float &scale   [[buffer(10)]],\n\
        constant uint  &nsplit  [[buffer(11)]],\n\
        uint3 gid  [[threadgroup_position_in_grid]],\n\
        uint3 tpos [[thread_position_in_threadgroup]]) {\n\
    const uint h = gid.x;\n\
    const uint sp = gid.y;\n\
    const uint e = tpos.x;              /* lane 0..31 */\n\
    const uint L = kv_lora / 32u;       /* latent elements per lane, <=16 */\n\
    const uint chunk = (seq + nsplit - 1u) / nsplit;\n\
    const uint tbeg = sp * chunk;\n\
    const uint tend = min(tbeg + chunk, seq);\n\
    const uint po = h * nsplit + sp;\n\
    float acc[16];\n\
    for (uint i = 0; i < L; ++i) acc[i] = 0.0f;\n\
    if (tbeg >= tend) {\n\
        for (uint i = 0; i < L; ++i) plora[(ulong)po * kv_lora + e * L + i] = 0.0f;\n\
        if (e == 0u) { pm[po] = -INFINITY; ps[po] = 0.0f; }\n\
        return;\n\
    }\n\
    device const float *ql = qk_low + (ulong)h * kv_lora;\n\
    device const float *qp = q_pe   + (ulong)h * qk_rope;\n\
    float qlane[16];\n\
    for (uint i = 0; i < L; ++i) qlane[i] = ql[e * L + i];\n\
    float M = -INFINITY;\n\
    float S = 0.0f;\n\
    for (uint t = tbeg; t < tend; ++t) {\n\
        device const float *lat = latent + (ulong)t * kv_lora;\n\
        float qk = 0.0f;\n\
        for (uint i = 0; i < L; ++i) qk += qlane[i] * lat[e * L + i];\n\
        /* rope part: stride the lanes over qk_rope, then one reduction for both terms */\n\
        device const float *kp = k_pe + (ulong)t * qk_rope;\n\
        float pe = 0.0f;\n\
        for (uint r = e; r < qk_rope; r += 32u) pe += qp[r] * kp[r];\n\
        const float sc = scale * simd_sum(qk + pe);\n\
        const float m_new = max(M, sc);\n\
        const float corr = exp(M - m_new);\n\
        const float p = exp(sc - m_new);\n\
        S = S * corr + p;\n\
        for (uint i = 0; i < L; ++i) acc[i] = acc[i] * corr + p * lat[e * L + i];\n\
        M = m_new;\n\
    }\n\
    for (uint i = 0; i < L; ++i) plora[(ulong)po * kv_lora + e * L + i] = acc[i];\n\
    if (e == 0u) { pm[po] = M; ps[po] = S; }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_latent_splitk compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_mla_latent_splitk", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_latent_splitk lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_mla_latent_splitk pipeline failed: {}", e))?;
        let _ = self.glm_mla_latent_splitk_pipeline.set(pso);
        Ok(self.glm_mla_latent_splitk_pipeline.get().unwrap())
    }

    /// SPLIT-K LATENT MLA DECODE, pass 2: merge partials, then apply the Q8_0 V projection once.
    pub(crate) fn ensure_glm_mla_latent_combine_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_latent_combine_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_latent_combine(\n\
        device const float *plora [[buffer(0)]],\n\
        device const float *pm    [[buffer(1)]],\n\
        device const float *ps    [[buffer(2)]],\n\
        device const uchar *vb    [[buffer(3)]],\n\
        device float       *out   [[buffer(4)]],\n\
        constant uint  &kv_lora [[buffer(5)]],\n\
        constant uint  &vhd     [[buffer(6)]],\n\
        constant uint  &nsplit  [[buffer(7)]],\n\
        uint3 gid  [[threadgroup_position_in_grid]],\n\
        uint3 tpos [[thread_position_in_threadgroup]]) {\n\
    const uint h = gid.x;\n\
    const uint e = tpos.x;\n\
    threadgroup float lora[512];\n\
    float M = -INFINITY;\n\
    for (uint s = 0; s < nsplit; ++s) M = max(M, pm[h * nsplit + s]);\n\
    float S = 0.0f;\n\
    if (M != -INFINITY) {\n\
        for (uint s = 0; s < nsplit; ++s) {\n\
            const float mi = pm[h * nsplit + s];\n\
            if (mi == -INFINITY) continue;\n\
            S += ps[h * nsplit + s] * exp(mi - M);\n\
        }\n\
    }\n\
    const float inv = (S > 0.0f) ? (1.0f / S) : 0.0f;\n\
    for (uint l = e; l < kv_lora; l += 32u) {\n\
        float v = 0.0f;\n\
        if (M != -INFINITY) {\n\
            for (uint s = 0; s < nsplit; ++s) {\n\
                const float mi = pm[h * nsplit + s];\n\
                if (mi == -INFINITY) continue;\n\
                v += plora[(ulong)(h * nsplit + s) * kv_lora + l] * exp(mi - M);\n\
            }\n\
        }\n\
        lora[l] = v * inv;\n\
    }\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    const uint nblk = kv_lora / 32u;\n\
    device float *ob = out + (ulong)h * vhd;\n\
    for (uint d = e; d < vhd; d += 32u) {\n\
        device const uchar *row = vb + (ulong)(h * vhd + d) * (ulong)(nblk * 34u);\n\
        float a = 0.0f;\n\
        for (uint b = 0; b < nblk; ++b) {\n\
            device const uchar *bp = row + (ulong)b * 34ul;\n\
            ushort hb = (ushort)bp[0] | ((ushort)bp[1] << 8);\n\
            const float dq = (float)as_type<half>(hb);\n\
            const uint base = b * 32u;\n\
            for (uint i = 0; i < 32u; ++i) a += dq * (float)(int)(char)bp[2u + i] * lora[base + i];\n\
        }\n\
        ob[d] = a;\n\
    }\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_latent_combine compile failed: {}", e))?;
        let f = lib
            .get_function("ds4_kernel_glm_mla_latent_combine", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_latent_combine lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| anyhow::anyhow!("glm_mla_latent_combine pipeline failed: {}", e))?;
        let _ = self.glm_mla_latent_combine_pipeline.set(pso);
        Ok(self.glm_mla_latent_combine_pipeline.get().unwrap())
    }

    pub(crate) fn ensure_glm_mla_attn_latent_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_mla_attn_latent_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_mla_attn_latent(\n\
        device const float *qk_low [[buffer(0)]],\n\
        device const float *q_pe   [[buffer(1)]],\n\
        device const float *latent [[buffer(2)]],\n\
        device const float *k_pe   [[buffer(3)]],\n\
        device const uchar *vb     [[buffer(4)]],\n\
        device float       *out    [[buffer(5)]],\n\
        constant uint  &seq     [[buffer(6)]],\n\
        constant uint  &nh      [[buffer(7)]],\n\
        constant uint  &kv_lora [[buffer(8)]],\n\
        constant uint  &qk_rope [[buffer(9)]],\n\
        constant uint  &vhd     [[buffer(10)]],\n\
        constant float &scale   [[buffer(11)]],\n\
        constant uint  &lat_stride [[buffer(12)]],\n\
        uint h [[thread_position_in_grid]]) {\n\
    threadgroup float lora[512];  /* kv_lora head-shared latent accumulator (1 tg/head) */\n\
    if (h >= nh) return;\n\
    device const float *ql = qk_low + (ulong)h * kv_lora;\n\
    device const float *qp = q_pe   + (ulong)h * qk_rope;\n\
    for (uint l = 0; l < kv_lora; ++l) lora[l] = 0.0f;\n\
    float M = -INFINITY;\n\
    float S = 0.0f;\n\
    for (uint t = 0; t < seq; ++t) {\n\
        device const float *lat = latent + (ulong)t * kv_lora;\n\
        float qk = 0.0f;\n\
        for (uint l = 0; l < kv_lora; ++l) qk += ql[l] * lat[l];\n\
        device const float *kp = k_pe + (ulong)t * qk_rope;\n\
        float pe = 0.0f;\n\
        for (uint r = 0; r < qk_rope; ++r) pe += qp[r] * kp[r];\n\
        float sc = scale * (qk + pe);\n\
        float m_new = max(M, sc);\n\
        float corr = exp(M - m_new);\n\
        float p = exp(sc - m_new);\n\
        S = S * corr + p;\n\
        for (uint l = 0; l < kv_lora; ++l) lora[l] = lora[l] * corr + p * lat[l];\n\
        M = m_new;\n\
    }\n\
    float inv = S > 0.0f ? 1.0f / S : 0.0f;\n\
    for (uint l = 0; l < kv_lora; ++l) lora[l] *= inv;\n\
    uint nblk = kv_lora / 32u;  /* 512 → 16 */\n\
    device float *ob = out + (ulong)h * vhd;\n\
    for (uint d = 0; d < vhd; ++d) {\n\
        device const uchar *row = vb + (ulong)(h * vhd + d) * (ulong)(nblk * 34u);\n\
        float acc = 0.0f;\n\
        for (uint b = 0; b < nblk; ++b) {\n\
            device const uchar *bp = row + (ulong)b * 34ul;\n\
            ushort hb = (ushort)bp[0] | ((ushort)bp[1] << 8);\n\
            float dq = (float)as_type<half>(hb);\n\
            uint base = b * 32u;\n\
            for (uint i = 0; i < 32u; ++i) {\n\
                int q = (int)(char)bp[2u + i];\n\
                acc += dq * (float)q * lora[base + i];\n\
            }\n\
        }\n\
        ob[d] = acc;\n\
    }\n\
    (void)lat_stride;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn_latent compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_mla_attn_latent", None)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn_latent lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_mla_attn_latent pipeline build failed: {}", e))?;
        let _ = self.glm_mla_attn_latent_pipeline.set(pso);
        Ok(self.glm_mla_attn_latent_pipeline.get().unwrap())
    }

    /// Gather lever — generic row gather: `dst[k·D + d] = src[idx[k]·D + d]` for
    /// k<K_sel, d<D. One thread per output element. Compacts the ascending top-k
    /// rows of a resident ring (latent: D=kv_lora; k_pe: D=qk_rope) into a
    /// K_sel-length buffer so the absorb + row-MLA run over K_sel, not n_kv.
    pub(crate) fn ensure_glm_row_gather_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_row_gather_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_row_gather(\n\
        device const float *src [[buffer(0)]],\n\
        device const int   *idx [[buffer(1)]],\n\
        device float       *dst [[buffer(2)]],\n\
        constant uint &k_sel [[buffer(3)]],\n\
        constant uint &dim   [[buffer(4)]],\n\
        uint gid [[thread_position_in_grid]]) {\n\
    if (gid >= k_sel * dim) return;\n\
    uint k = gid / dim;\n\
    uint d = gid % dim;\n\
    dst[gid] = src[(ulong)idx[k] * dim + d];\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_row_gather compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_row_gather", None)
            .map_err(|e| anyhow::anyhow!("glm_row_gather lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_row_gather pipeline build failed: {}", e))?;
        let _ = self.glm_row_gather_pipeline.set(pso);
        Ok(self.glm_row_gather_pipeline.get().unwrap())
    }

    /// GLM MLA attention on Metal. Computes `out[seq, nh, vhd]` from the
    /// per-head roped q_nope/q_pe, the absorbed k_abs/v_abs, the shared roped
    /// k_pe, and a per-(s,t) byte mask (1 = attendable: causal ∧ top-k). Matches
    /// the `glm5_ref::attention` softmax block element-for-element.
    ///
    /// Shapes (row-major f32 unless noted):
    ///   q_nope [seq, nh, qk_nope]   q_pe [seq, nh, qk_rope]
    ///   k_abs  [nh, seq, qk_nope]   v_abs [nh, seq, vhd]   k_pe [seq, qk_rope]
    ///   mask   [seq, seq] (u8)      → out [seq, nh, vhd]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_mla_attn_impl(
        &self,
        q_nope: &[f32],
        q_pe: &[f32],
        k_abs: &[f32],
        v_abs: &[f32],
        k_pe: &[f32],
        mask: &[u8],
        seq: usize,
        nh: usize,
        qk_nope: usize,
        qk_rope: usize,
        vhd: usize,
        scale: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(seq > 0 && nh > 0 && vhd > 0, "glm_mla_attn: empty dims");
        anyhow::ensure!(
            q_nope.len() == seq * nh * qk_nope,
            "glm_mla_attn: q_nope len"
        );
        anyhow::ensure!(q_pe.len() == seq * nh * qk_rope, "glm_mla_attn: q_pe len");
        anyhow::ensure!(k_abs.len() == nh * seq * qk_nope, "glm_mla_attn: k_abs len");
        anyhow::ensure!(v_abs.len() == nh * seq * vhd, "glm_mla_attn: v_abs len");
        anyhow::ensure!(k_pe.len() == seq * qk_rope, "glm_mla_attn: k_pe len");
        anyhow::ensure!(mask.len() == seq * seq, "glm_mla_attn: mask len");

        let pipeline = self.ensure_glm_mla_attn_pipeline()?.to_owned();
        let qn_buf = new_input_buffer(&self.device, q_nope);
        let qp_buf = new_input_buffer(&self.device, q_pe);
        let ka_buf = new_input_buffer(&self.device, k_abs);
        let va_buf = new_input_buffer(&self.device, v_abs);
        let kp_buf = new_input_buffer(&self.device, k_pe);
        let mask_buf = new_input_buffer(&self.device, mask);
        let out_buf = new_output_buffer::<f32>(&self.device, seq * nh * vhd);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &qn_buf, 0);
        crate::macos::cc_sb(enc, 1, &qp_buf, 0);
        crate::macos::cc_sb(enc, 2, &ka_buf, 0);
        crate::macos::cc_sb(enc, 3, &va_buf, 0);
        crate::macos::cc_sb(enc, 4, &kp_buf, 0);
        crate::macos::cc_sb(enc, 5, &mask_buf, 0);
        crate::macos::cc_sb(enc, 6, &out_buf, 0);
        let (seq_u, nh_u, qkn_u, qkr_u, vhd_u) = (
            seq as u32,
            nh as u32,
            qk_nope as u32,
            qk_rope as u32,
            vhd as u32,
        );
        enc.set_bytes(7, 4, &seq_u as *const _ as *const _);
        enc.set_bytes(8, 4, &nh_u as *const _ as *const _);
        enc.set_bytes(9, 4, &qkn_u as *const _ as *const _);
        enc.set_bytes(10, 4, &qkr_u as *const _ as *const _);
        enc.set_bytes(11, 4, &vhd_u as *const _ as *const _);
        enc.set_bytes(12, 4, &scale as *const _ as *const _);
        enc.set_bytes(13, 4, &seq_u as *const _ as *const _); // k_stride = seq (contiguous)
                                                              // One thread per (s,h); pick a threadgroup that tiles nh on x.
        let tgx = (nh as u64).min(32).max(1);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((nh as u64).div_ceil(tgx), seq as u64, 1),
            metal::MTLSize::new(tgx, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_mla_attn_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, seq * nh * vhd) })
    }

    // ──────────────────── DSA indexer score kernel (B2) ──────────────────
    //
    // The one genuinely-new GLM kernel. The V3.2 full-KV indexer scores each KV
    // position with a relu-weighted multi-head dot:
    //
    //   scores[s,t] = Σ_h weights[s,h] * relu( Σ_d q[s,h,d]·k[t,d] )   (t ≤ s)
    //
    // over the FULL KV (head_dim=128, 32 indexer heads in prod), masked causal;
    // disallowed positions get −inf so they sink to the end of the subsequent
    // top-k select. q is per (s,h) and already roped; k is per t and already
    // roped+normed; weights are the pre-scaled weights_proj output. This feeds
    // the EXISTING ds4_argsort / encode_indexer_topk_batched top-k (reused, not
    // rebuilt). One thread per (s,t).

    /// Build (or fetch cached) the GLM indexer-score pipeline.
    pub(crate) fn ensure_glm_indexer_score_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_indexer_score_pipeline.get() {
            return Ok(p);
        }
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_indexer_score(\n\
        device const float *q       [[buffer(0)]],\n\
        device const float *k       [[buffer(1)]],\n\
        device const float *weights [[buffer(2)]],\n\
        device const uchar *mask    [[buffer(3)]],\n\
        device float       *scores  [[buffer(4)]],\n\
        constant uint  &seq     [[buffer(5)]],\n\
        constant uint  &n_heads [[buffer(6)]],\n\
        constant uint  &hd      [[buffer(7)]],\n\
        uint2 gid [[thread_position_in_grid]]) {\n\
    uint s = gid.y;\n\
    uint t = gid.x;\n\
    if (s >= seq || t >= seq) return;\n\
    if (mask[(ulong)s*seq + t] == 0) { scores[(ulong)s*seq + t] = -INFINITY; return; }\n\
    device const float *kt = k + (ulong)t * hd;\n\
    float acc = 0.0f;\n\
    for (uint h = 0; h < n_heads; ++h) {\n\
        device const float *qh = q + ((ulong)(s*n_heads + h)) * hd;\n\
        float dot = 0.0f;\n\
        for (uint d = 0; d < hd; ++d) dot += qh[d] * kt[d];\n\
        float relu = dot > 0.0f ? dot : 0.0f;\n\
        acc += relu * weights[(ulong)s*n_heads + h];\n\
    }\n\
    scores[(ulong)s*seq + t] = acc;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_indexer_score library compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_indexer_score", None)
            .map_err(|e| anyhow::anyhow!("glm_indexer_score function lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_indexer_score pipeline build failed: {}", e))?;
        let _ = self.glm_indexer_score_pipeline.set(pso);
        Ok(self.glm_indexer_score_pipeline.get().unwrap())
    }

    /// GLM DSA indexer full-KV score on Metal. Returns `scores[seq, seq]` where
    /// `scores[s,t] = Σ_h weights[s,h]·relu(q[s,h]·k[t])` for `mask[s,t]==1`,
    /// else `−inf`. Matches the score assembly in `glm5_ref::indexer_topk`.
    ///
    /// Shapes: q [seq, n_heads, hd], k [seq, hd], weights [seq, n_heads],
    /// mask [seq, seq] (u8). The caller feeds `scores` to the existing argsort /
    /// `encode_indexer_topk_batched` for the top-k select.
    pub(crate) fn glm_indexer_score_impl(
        &self,
        q: &[f32],
        k: &[f32],
        weights: &[f32],
        mask: &[u8],
        seq: usize,
        n_heads: usize,
        hd: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            seq > 0 && n_heads > 0 && hd > 0,
            "glm_indexer_score: empty dims"
        );
        anyhow::ensure!(q.len() == seq * n_heads * hd, "glm_indexer_score: q len");
        anyhow::ensure!(k.len() == seq * hd, "glm_indexer_score: k len");
        anyhow::ensure!(
            weights.len() == seq * n_heads,
            "glm_indexer_score: weights len"
        );
        anyhow::ensure!(mask.len() == seq * seq, "glm_indexer_score: mask len");

        let pipeline = self.ensure_glm_indexer_score_pipeline()?.to_owned();
        let q_buf = new_input_buffer(&self.device, q);
        let k_buf = new_input_buffer(&self.device, k);
        let w_buf = new_input_buffer(&self.device, weights);
        let mask_buf = new_input_buffer(&self.device, mask);
        let out_buf = new_output_buffer::<f32>(&self.device, seq * seq);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &q_buf, 0);
        crate::macos::cc_sb(enc, 1, &k_buf, 0);
        crate::macos::cc_sb(enc, 2, &w_buf, 0);
        crate::macos::cc_sb(enc, 3, &mask_buf, 0);
        crate::macos::cc_sb(enc, 4, &out_buf, 0);
        let (seq_u, nh_u, hd_u) = (seq as u32, n_heads as u32, hd as u32);
        enc.set_bytes(5, 4, &seq_u as *const _ as *const _);
        enc.set_bytes(6, 4, &nh_u as *const _ as *const _);
        enc.set_bytes(7, 4, &hd_u as *const _ as *const _);
        let tgx = (seq as u64).min(32).max(1);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((seq as u64).div_ceil(tgx), seq as u64, 1),
            metal::MTLSize::new(tgx, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_indexer_score_impl");
        Ok(unsafe { read_buffer::<f32>(&out_buf, seq * seq) })
    }

    /// Build (or fetch cached) the single-row resident indexer-score pipeline.
    pub(crate) fn ensure_glm_indexer_score_row_pipeline(
        &self,
    ) -> Result<&metal::ComputePipelineState> {
        if let Some(p) = self.glm_indexer_score_row_pipeline.get() {
            return Ok(p);
        }
        // One thread per cached position t: score[t] = Σ_h weights[h]·relu(q[h]·k[t]).
        // Byte-for-byte the square kernel's last (s) row with mask all-1: same Σ_h
        // (outer) over Σ_d (inner dot) order, same relu, same f32 values from the ring.
        let src = "\
#include <metal_stdlib>\n\
using namespace metal;\n\
kernel void ds4_kernel_glm_indexer_score_row(\n\
        device const float *q       [[buffer(0)]],\n\
        device const float *k       [[buffer(1)]],\n\
        device const float *weights [[buffer(2)]],\n\
        device float       *scores  [[buffer(3)]],\n\
        constant uint  &seq     [[buffer(4)]],\n\
        constant uint  &n_heads [[buffer(5)]],\n\
        constant uint  &hd      [[buffer(6)]],\n\
        uint t [[thread_position_in_grid]]) {\n\
    if (t >= seq) return;\n\
    device const float *kt = k + (ulong)t * hd;\n\
    float acc = 0.0f;\n\
    for (uint h = 0; h < n_heads; ++h) {\n\
        device const float *qh = q + (ulong)h * hd;\n\
        float dot = 0.0f;\n\
        for (uint d = 0; d < hd; ++d) dot += qh[d] * kt[d];\n\
        float relu = dot > 0.0f ? dot : 0.0f;\n\
        acc += relu * weights[h];\n\
    }\n\
    scores[t] = acc;\n\
}\n";
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("glm_indexer_score_row compile failed: {}", e))?;
        let func = lib
            .get_function("ds4_kernel_glm_indexer_score_row", None)
            .map_err(|e| anyhow::anyhow!("glm_indexer_score_row lookup failed: {}", e))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("glm_indexer_score_row pipeline build failed: {}", e))?;
        let _ = self.glm_indexer_score_row_pipeline.set(pso);
        Ok(self.glm_indexer_score_row_pipeline.get().unwrap())
    }

    /// Resident single-query-row indexer score. Reads the cached idx_k DIRECTLY off
    /// the resident ring `idx_k` (`[seq·hd]`, no host readback) and scores the new
    /// query `q` (`[n_heads·hd]`) / `weights` (`[n_heads]`) against all `seq` cached
    /// positions. Returns `scores[seq]` (small). Bit-identical to
    /// `glm_indexer_score_impl`'s last row with an all-1 mask.
    pub(crate) fn glm_indexer_score_row_resident(
        &self,
        q: &[f32],
        weights: &[f32],
        idx_k: &crate::deferred::DeferredBuf,
        seq: usize,
        n_heads: usize,
        hd: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            seq > 0 && n_heads > 0 && hd > 0,
            "indexer_score_row: empty dims"
        );
        anyhow::ensure!(q.len() == n_heads * hd, "indexer_score_row: q len");
        anyhow::ensure!(weights.len() == n_heads, "indexer_score_row: weights len");
        anyhow::ensure!(
            idx_k.len() >= seq * hd,
            "indexer_score_row: ring {} < seq*hd {}",
            idx_k.len(),
            seq * hd
        );
        let pipeline = self.ensure_glm_indexer_score_row_pipeline()?.to_owned();
        let q_buf = new_input_buffer(&self.device, q);
        let w_buf = new_input_buffer(&self.device, weights);
        let out_buf = new_output_buffer::<f32>(&self.device, seq);

        let cmd_buf = self.command_queue.new_command_buffer();
        let enc = crate::macos::shared_compute_enc(cmd_buf);
        enc.set_compute_pipeline_state(&pipeline);
        crate::macos::cc_sb(enc, 0, &q_buf, 0);
        crate::macos::cc_sb(enc, 1, idx_k.buffer(), 0);
        crate::macos::cc_sb(enc, 2, &w_buf, 0);
        crate::macos::cc_sb(enc, 3, &out_buf, 0);
        let (seq_u, nh_u, hd_u) = (seq as u32, n_heads as u32, hd as u32);
        enc.set_bytes(4, 4, &seq_u as *const _ as *const _);
        enc.set_bytes(5, 4, &nh_u as *const _ as *const _);
        enc.set_bytes(6, 4, &hd_u as *const _ as *const _);
        let tg = (seq as u64).min(256).max(1);
        crate::macos::cc_dispatch_barrier();
        enc.dispatch_thread_groups(
            metal::MTLSize::new((seq as u64).div_ceil(tg), 1, 1),
            metal::MTLSize::new(tg, 1, 1),
        );
        crate::macos::end_shared_compute_enc(enc);
        self.commit_wait_traced(cmd_buf, "glm_indexer_score_row_resident");
        Ok(unsafe { read_buffer::<f32>(&out_buf, seq) })
    }

    // ───────── codegen-emitted kernels (cuTile → cutile_bridge → mlir_to_msl) ─────────
    //
    // The MSL is `include_str!`d from `src/generated/`, which is a copy of
    // `pldi_lambda_tile/bench_cutile/generated_kernels/` -- the checked-in emitter output.
    // Embedding the file rather than pasting the body means a stale kernel cannot drift
    // away from its MLIR unnoticed, which is exactly how the rope kernel ended up computing
    // `x_lo*cos - x_lo*sin` for two weeks.

    /// Generated SwiGLU (`ds4_kernel_glm_silu_mul`): composed silu(gate) * up.
    pub(crate) fn ensure_gen_silu_mul_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        self.build_gen_pipeline(
            &self.gen_silu_mul_pipeline,
            include_str!("generated/k_grout_silu.llvm.metal"),
            "ds4_kernel_glm_silu_mul",
        )
    }

    /// Generated TRANSPOSED-B matmul (`grout_gemm_f16_t`): B comes from a permuted
    /// partition, so it reads the engine's `[d_out][d_in]` weight layout directly via a
    /// transposed `simdgroup_load`. The untransposed twin gets 812/1024 lanes wrong on
    /// this layout -- see `GEMM_WIRING_BLOCKED.md`.
    pub(crate) fn ensure_gen_gemm_t_pipeline(&self) -> Result<&metal::ComputePipelineState> {
        self.build_gen_pipeline(
            &self.gen_gemm_t_pipeline,
            include_str!("generated/k_gemm_t.metal"),
            "grout_gemm_f16_t",
        )
    }

    /// Compile one generated kernel into `slot`, or return the already-built pipeline.
    fn build_gen_pipeline<'a>(
        &'a self,
        slot: &'a std::sync::OnceLock<metal::ComputePipelineState>,
        src: &str,
        fname: &str,
    ) -> Result<&'a metal::ComputePipelineState> {
        if let Some(p) = slot.get() {
            return Ok(p);
        }
        let options = metal::CompileOptions::new();
        let lib = self
            .device
            .new_library_with_source(src, &options)
            .map_err(|e| anyhow::anyhow!("{fname}: generated library compile failed: {e}"))?;
        let func = lib
            .get_function(fname, None)
            .map_err(|e| anyhow::anyhow!("{fname}: generated function lookup failed: {e}"))?;
        let pso = self
            .device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| anyhow::anyhow!("{fname}: generated pipeline build failed: {e}"))?;
        let _ = slot.set(pso);
        Ok(slot.get().unwrap())
    }
}
