#include <metal_stdlib>
using namespace metal;

kernel void attention_decode(
    device const float* Q        [[buffer(0)]],
    device const float* K        [[buffer(1)]],
    device const float* V        [[buffer(2)]],
    device float*       out      [[buffer(3)]],
    constant uint& seq_len       [[buffer(4)]],
    constant uint& max_seq       [[buffer(5)]],
    constant uint& head_dim      [[buffer(6)]],
    constant uint& num_heads     [[buffer(7)]],
    constant uint& num_kv_heads  [[buffer(8)]],
    uint tid    [[thread_position_in_threadgroup]],
    uint head   [[threadgroup_position_in_grid]],
    uint tcount [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]])
{
    if (head >= num_heads) return;

    const float scale = rsqrt(float(head_dim));
    const uint group_size = num_heads / num_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_off = head * head_dim;
    const uint kv_off = kv_head * max_seq * head_dim;

    threadgroup float scores[256];
    threadgroup float shared[8];

    // compute attention scores, parallel over K positions
    for (uint pos = tid; pos < seq_len; pos += tcount) {
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d++) {
            dot += Q[q_off + d] * K[kv_off + pos * head_dim + d];
        }
        scores[pos] = dot * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel max reduction
    float local_max = -MAXFLOAT;
    for (uint pos = tid; pos < seq_len; pos += tcount) {
        local_max = max(local_max, scores[pos]);
    }
    local_max = simd_max(local_max);
    if (simd_lane == 0) shared[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simd = (tcount + 31) / 32;
    if (tid == 0) {
        float m = shared[0];
        for (uint i = 1; i < num_simd; i++) m = max(m, shared[i]);
        shared[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float global_max = shared[0];

    // parallel exp + sum
    float local_sum = 0.0f;
    for (uint pos = tid; pos < seq_len; pos += tcount) {
        float e = exp(scores[pos] - global_max);
        scores[pos] = e;
        local_sum += e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    local_sum = simd_sum(local_sum);
    if (simd_lane == 0) shared[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < num_simd; i++) s += shared[i];
        shared[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / shared[0];

    // normalize scores
    for (uint pos = tid; pos < seq_len; pos += tcount) {
        scores[pos] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // weighted V sum, parallel over head_dim
    uint out_off = head * head_dim;
    for (uint d = tid; d < head_dim; d += tcount) {
        float acc = 0.0f;
        for (uint pos = 0; pos < seq_len; pos++) {
            acc += scores[pos] * V[kv_off + pos * head_dim + d];
        }
        out[out_off + d] = acc;
    }
}
