#include <metal_stdlib>
using namespace metal;

// Fused gate+up matvec: reads activation vector once, computes both gate and up projections
// Saves 50% activation bandwidth for the MLP bottleneck
// One threadgroup per output element. Row < N_gate does gate, row >= N_gate does up.
// Since gate and up have the same dimensions, we dispatch 2*N threadgroups.
kernel void matvec_f16_gate_up(
    device const float* A      [[buffer(0)]],   // activation vector, length K
    device const bfloat*  W_gate [[buffer(1)]],   // gate weights (N, K), f16
    device const bfloat*  W_up   [[buffer(2)]],   // up weights (N, K), f16
    device float*       C_gate [[buffer(3)]],   // gate output, length N
    device float*       C_up   [[buffer(4)]],   // up output, length N
    constant uint&      K      [[buffer(5)]],
    constant uint&      N      [[buffer(6)]],   // N = intermediate_size
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    // First N groups → gate, next N groups → up
    bool is_up = (gid >= N);
    uint row = is_up ? (gid - N) : gid;
    if (row >= N) return;

    device const bfloat* W = is_up ? W_up : W_gate;

    float sum = 0.0f;
    uint base = row * K;
    uint K4 = (K / 4) * 4;
    for (uint i = tid * 4; i < K4; i += tpg * 4) {
        float4 a = float4(A[i], A[i+1], A[i+2], A[i+3]);
        bfloat4 b = *reinterpret_cast<device const bfloat4*>(W + base + i);
        sum += dot(a, float4(b));
    }
    for (uint i = K4 + tid; i < K; i += tpg) {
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
        if (is_up) C_up[row] = total;
        else       C_gate[row] = total;
    }
}

// Fused gate_up + silu_mul: computes gate, up, then silu(gate)*up in one kernel
// Even more aggressive fusion — eliminates gate/up intermediate buffers entirely
// Row 0..N-1 each computes one output element
kernel void matvec_f16_gate_up_silu(
    device const float* A      [[buffer(0)]],   // activation vector, length K
    device const bfloat*  W_gate [[buffer(1)]],   // gate weights (N, K), f16
    device const bfloat*  W_up   [[buffer(2)]],   // up weights (N, K), f16
    device float*       C      [[buffer(3)]],   // output = silu(gate) * up, length N
    constant uint&      K      [[buffer(4)]],
    constant uint&      N      [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    uint row = gid;
    if (row >= N) return;

    float sum_gate = 0.0f;
    float sum_up = 0.0f;
    uint base = row * K;
    uint K4 = (K / 4) * 4;
    for (uint i = tid * 4; i < K4; i += tpg * 4) {
        float4 a = float4(A[i], A[i+1], A[i+2], A[i+3]);
        bfloat4 bg = *reinterpret_cast<device const bfloat4*>(W_gate + base + i);
        bfloat4 bu = *reinterpret_cast<device const bfloat4*>(W_up + base + i);
        sum_gate += dot(a, float4(bg));
        sum_up   += dot(a, float4(bu));
    }
    for (uint i = K4 + tid; i < K; i += tpg) {
        float a = A[i];
        sum_gate += a * float(W_gate[base + i]);
        sum_up   += a * float(W_up[base + i]);
    }

    sum_gate = simd_sum(sum_gate);
    sum_up   = simd_sum(sum_up);

    constexpr uint MAX_SIMD_GROUPS = 256 / 32;
    threadgroup float shared_gate[MAX_SIMD_GROUPS];
    threadgroup float shared_up[MAX_SIMD_GROUPS];

    uint simd_lane = tid % 32;
    uint simd_group = tid / 32;
    uint num_simd_groups = tpg / 32;

    if (simd_lane == 0) {
        shared_gate[simd_group] = sum_gate;
        shared_up[simd_group] = sum_up;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float g = 0.0f, u = 0.0f;
        for (uint s = 0; s < num_simd_groups; s++) {
            g += shared_gate[s];
            u += shared_up[s];
        }
        // silu(g) * u
        C[row] = (g / (1.0f + exp(-g))) * u;
    }
}
