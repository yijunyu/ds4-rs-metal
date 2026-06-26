#include <metal_stdlib>
using namespace metal;

// Decode path: M=1 matrix-vector product with f16 weights
// One threadgroup per output element, cooperative reduction via simd_sum + shared mem
kernel void matvec_f16(
    device const float* A [[buffer(0)]],     // activation vector, length K
    device const bfloat*  B [[buffer(1)]],      // weight matrix (N, K), f16
    device float*       C [[buffer(2)]],      // output vector, length N
    constant uint&      M [[buffer(3)]],      // always 1 for decode
    constant uint&      K [[buffer(4)]],
    constant uint&      N [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    uint row = gid;
    if (row >= N) return;

    float sum = 0.0f;
    uint base = row * K;
    // Vectorized: process 4 elements per iteration
    uint K4 = (K / 4) * 4;
    for (uint i = tid * 4; i < K4; i += tpg * 4) {
        float4 a = float4(A[i], A[i+1], A[i+2], A[i+3]);
        bfloat4 b = *reinterpret_cast<device const bfloat4*>(B + base + i);
        sum += dot(a, float4(b));
    }
    // Remainder
    for (uint i = K4 + tid; i < K; i += tpg) {
        sum += A[i] * float(B[base + i]);
    }

    // Intra-SIMD-group reduction
    sum = simd_sum(sum);

    // Cross-SIMD-group reduction via shared memory
    constexpr uint MAX_SIMD_GROUPS = 256 / 32; // 8
    threadgroup float shared[MAX_SIMD_GROUPS];

    uint simd_lane = tid % 32;
    uint simd_group = tid / 32;
    uint num_simd_groups = tpg / 32;

    if (simd_lane == 0) {
        shared[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_simd_groups; s++) {
            total += shared[s];
        }
        C[row] = total;
    }
}

// Decode path with bias
kernel void matvec_f16_bias(
    device const float* A    [[buffer(0)]],
    device const bfloat*  B    [[buffer(1)]],
    device float*       C    [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant uint&      M    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    constant uint&      N    [[buffer(6)]],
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

    if (simd_lane == 0) {
        shared[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_simd_groups; s++) {
            total += shared[s];
        }
        C[row] = total + bias[row];
    }
}

// Prefill path: general matmul with f16 weights, one thread per output element
// C[i,j] = sum_k A[i*K+k] * float(B[j*K+k])  — B is (N, K) transposed layout
kernel void matmul_f16(
    device const float* A [[buffer(0)]],
    device const bfloat*  B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint&      M [[buffer(3)]],
    constant uint&      K [[buffer(4)]],
    constant uint&      N [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M * N) return;

    uint row = gid / N;
    uint col = gid % N;

    float sum = 0.0f;
    uint a_base = row * K;
    uint b_base = col * K;

    // 4x unrolled loop
    uint k = 0;
    uint K4 = (K / 4) * 4;
    for (; k < K4; k += 4) {
        sum += A[a_base + k]     * float(B[b_base + k]);
        sum += A[a_base + k + 1] * float(B[b_base + k + 1]);
        sum += A[a_base + k + 2] * float(B[b_base + k + 2]);
        sum += A[a_base + k + 3] * float(B[b_base + k + 3]);
    }
    for (; k < K; k++) {
        sum += A[a_base + k] * float(B[b_base + k]);
    }

    C[row * N + col] = sum;
}

// Prefill path with bias
kernel void matmul_f16_bias(
    device const float* A    [[buffer(0)]],
    device const bfloat*  B    [[buffer(1)]],
    device float*       C    [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant uint&      M    [[buffer(4)]],
    constant uint&      K    [[buffer(5)]],
    constant uint&      N    [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M * N) return;

    uint row = gid / N;
    uint col = gid % N;

    float sum = 0.0f;
    uint a_base = row * K;
    uint b_base = col * K;

    uint k = 0;
    uint K4 = (K / 4) * 4;
    for (; k < K4; k += 4) {
        sum += A[a_base + k]     * float(B[b_base + k]);
        sum += A[a_base + k + 1] * float(B[b_base + k + 1]);
        sum += A[a_base + k + 2] * float(B[b_base + k + 2]);
        sum += A[a_base + k + 3] * float(B[b_base + k + 3]);
    }
    for (; k < K; k++) {
        sum += A[a_base + k] * float(B[b_base + k]);
    }

    C[row * N + col] = sum + bias[col];
}
