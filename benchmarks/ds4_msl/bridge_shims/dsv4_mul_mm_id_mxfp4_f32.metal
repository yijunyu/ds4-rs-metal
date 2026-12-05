// Batched routed-expert matmul (mm_id) for MXFP4 experts -- the chunked-prefill
// MoE engine for DeepSeek-V4-Flash-MXFP4.
//
// WHY THIS EXISTS. encode_moe_chain_mm_qx_k_auto (deferred.rs) maps each expert
// tensor's quant type to a kernel_mul_mm_id_* pipeline, and this bridge library
// (antirez's older upstream tree + these shims) had none for MXFP4. Every
// 1019-token prefill of the MXFP4 model faulted ("mm_id MoE chain: unsupported
// quant MXFP4") and fell back to per-token prefill, which streamed the whole
// ~156 GB expert set at 271 MB/s (167.7 GB in 634 s, v41-prefill round 10).
//
// WHAT IT IS. One instantiation of the kernel_mul_mm_id template that moe.metal
// already defines (this shim is concatenated after it), with nl = 2 and the
// same block decode antirez's V4.1 moe.metal uses for its own
// kernel_mul_mm_id_mxfp4_f32: a 32-value block is one E8M0 exponent byte plus
// 16 bytes of E2M1 nibbles, low nibbles = values [0,16), high = [16,32).
// The block type and helpers carry a ds4_mm_ prefix so nothing collides with
// the emitted MXFP4 matvec library or a future upstream sync.

#ifndef QK_MXFP4
#define QK_MXFP4 32
#endif

struct ds4_mm_block_mxfp4 {
    uchar e;
    uchar qs[QK_MXFP4/2];
};

static constant float ds4_mm_mxfp4_values[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float ds4_mm_e8m0_to_f32(uchar e) {
    const uint bits = e == 0 ? 0x00400000u : (uint)e << 23;
    return as_type<float>(bits);
}

template <typename type4x4>
void ds4_mm_dequantize_mxfp4(device const ds4_mm_block_mxfp4 *xb, short il, thread type4x4 &reg) {
    const float d = ds4_mm_e8m0_to_f32(xb->e);
    const uint shift = il == 0 ? 0u : 4u;
    FOR_UNROLL (short i = 0; i < QK_MXFP4/2; i++) {
        const uint q = ((uint)xb->qs[i] >> shift) & 0x0fu;
        reg[i/4][i%4] = d * ds4_mm_mxfp4_values[q];
    }
}

// The chain looks up both: _f32 for gate/up (f32 activations), _f16 for the
// down projection, whose input is the half SwiGLU mid.
template [[host_name("ds4_kernel_mul_mm_id_mxfp4_f32")]] kernel mul_mm_id kernel_mul_mm_id<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_mm_block_mxfp4, 2, ds4_mm_dequantize_mxfp4, float, float4x4, float, float2x4>;
template [[host_name("ds4_kernel_mul_mm_id_mxfp4_f16")]] kernel mul_mm_id_f16_rhs kernel_mul_mm_id<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_mm_block_mxfp4, 2, ds4_mm_dequantize_mxfp4, half, half4x4, half, half2x4>;
