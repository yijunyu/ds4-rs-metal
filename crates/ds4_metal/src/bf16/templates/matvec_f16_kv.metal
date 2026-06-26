#include <metal_stdlib>
using namespace metal;

// Fused K+V matvec: computes both K and V projections in one dispatch
// K and V have the same input dim (K_dim) and output dim (kv_dim = num_kv_heads * head_dim)
// First kv_dim threadgroups compute K, next kv_dim compute V
kernel void matvec_f16_kv_bias(
    device const float* A      [[buffer(0)]],   // input activation, length K_dim
    device const bfloat*  W_k    [[buffer(1)]],   // K weights (kv_dim, K_dim), f16
    device const bfloat*  W_v    [[buffer(2)]],   // V weights (kv_dim, K_dim), f16
    device float*       C_k    [[buffer(3)]],   // K output, length kv_dim
    device float*       C_v    [[buffer(4)]],   // V output, length kv_dim
    device const float* bias_k [[buffer(5)]],   // K bias, length kv_dim
    device const float* bias_v [[buffer(6)]],   // V bias, length kv_dim
    constant uint&      K_dim  [[buffer(7)]],   // input dimension
    constant uint&      kv_dim [[buffer(8)]],   // output dimension per head group
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    bool is_v = (gid >= kv_dim);
    uint row = is_v ? (gid - kv_dim) : gid;
    if (row >= kv_dim) return;

    device const bfloat* W = is_v ? W_v : W_k;

    float sum = 0.0f;
    uint base = row * K_dim;
    uint K4 = (K_dim / 4) * 4;
    for (uint i = tid * 4; i < K4; i += tpg * 4) {
        float4 a = float4(A[i], A[i+1], A[i+2], A[i+3]);
        bfloat4 b = *reinterpret_cast<device const bfloat4*>(W + base + i);
        sum += dot(a, float4(b));
    }
    for (uint i = K4 + tid; i < K_dim; i += tpg) {
        sum += A[i] * float(W[base + i]);
    }

    sum = simd_sum(sum);

    constexpr uint MAX_SIMD_GROUPS = 256 / 32;
    threadgroup float shared[MAX_SIMD_GROUPS];

    uint simd_lane = tid % 32;
    uint simd_group = tid / 32;
    uint num_simd_groups = tpg / 32;

    if (simd_lane == 0) shared[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_simd_groups; s++) total += shared[s];
        if (is_v) C_v[row] = total + bias_v[row];
        else      C_k[row] = total + bias_k[row];
    }
}
