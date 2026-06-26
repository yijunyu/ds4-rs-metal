#include <metal_stdlib>
using namespace metal;

// Cooperative matvec with f32 weights (for LM head / embedding weight reuse)
// One threadgroup per output element, 256 threads cooperate via simd_sum + shared mem
kernel void matvec_f32(
    device const float* A [[buffer(0)]],     // activation vector, length K
    device const float* B [[buffer(1)]],     // weight matrix (N, K), f32
    device float*       C [[buffer(2)]],     // output vector, length N
    constant uint&      M [[buffer(3)]],     // always 1 for decode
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
    for (uint i = tid; i < K; i += tpg) {
        sum += A[i] * B[base + i];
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
        C[row] = total;
    }
}
