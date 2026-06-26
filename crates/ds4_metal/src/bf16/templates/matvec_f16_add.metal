#include <metal_stdlib>
using namespace metal;

// Cooperative matvec with f16 weights + residual add
// C[row] = sum_k A[k] * float(B[row*K+k]) + R[row]
// Eliminates one dispatch + one buffer read/write vs separate matvec + add
kernel void matvec_f16_add(
    device const float* A [[buffer(0)]],     // activation vector, length K
    device const bfloat*  B [[buffer(1)]],      // weight matrix (N, K), f16
    device float*       C [[buffer(2)]],      // output vector, length N
    device const float* R [[buffer(3)]],      // residual vector, length N
    constant uint&      M [[buffer(4)]],      // always 1 for decode
    constant uint&      K [[buffer(5)]],
    constant uint&      N [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    uint row = gid;
    if (row >= N) return;

    float sum = 0.0f;
    uint base = row * K;
    uint K4 = (K / 4) * 4;
    for (uint i = tid * 4; i < K4; i += tpg * 4) {
        float4 a = float4(A[i], A[i+1], A[i+2], A[i+3]);
        bfloat4 b = *reinterpret_cast<device const bfloat4*>(B + base + i);
        sum += dot(a, float4(b));
    }
    for (uint i = K4 + tid; i < K; i += tpg) {
        sum += A[i] * float(B[base + i]);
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
        C[row] = total + R[row];
    }
}
