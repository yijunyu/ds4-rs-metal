// rms_norm — optimized with simd_sum reduction (2 barriers vs 8)
#include <metal_stdlib>
using namespace metal;

kernel void rms_norm(
    device const float* x     [[ buffer(0) ]],
    device const float* gamma [[ buffer(1) ]],
    device float*       out   [[ buffer(2) ]],
    constant uint&      N     [[ buffer(3) ]],
    constant float&     eps   [[ buffer(4) ]],
    uint tid    [[ thread_position_in_threadgroup ]],
    uint row    [[ threadgroup_position_in_grid ]],
    uint tcount [[ threads_per_threadgroup ]])
{
    uint base = row * N;

    // Sum of squares with stride loop
    float sum_sq = 0.0f;
    for (uint i = tid; i < N; i += tcount)
        sum_sq += x[base + i] * x[base + i];

    // 2-level reduction: simd_sum (intra-group) + shared mem (cross-group)
    sum_sq = simd_sum(sum_sq);

    constexpr uint MAX_SG = 256 / 32;
    threadgroup float shared[MAX_SG];
    uint simd_lane = tid % 32;
    uint simd_group = tid / 32;
    uint num_sg = tcount / 32;

    if (simd_lane == 0) shared[simd_group] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_sg; s++) total += shared[s];
        shared[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms = rsqrt(shared[0] / float(N) + eps);

    // Normalize and scale by gamma
    for (uint i = tid; i < N; i += tcount)
        out[base + i] = x[base + i] * rms * gamma[i];
}
